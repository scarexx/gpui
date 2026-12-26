//! Runs [`gpui::BackdropEffect`]s: copies the frame below each effect, then runs its compute and draw steps.

use super::*;
use gpui::{
    BackdropEffect, EffectBinding, EffectBlend, EffectContents, EffectFormat, EffectImage,
    EffectProgram, EffectShader, EffectStep, EffectTarget, EffectTexture, EffectTexturePool,
    PlacedEffect, effect_groups, effect_scissor, effect_steps_read_frame_before_write,
};
use std::{rc::Weak, sync};

/// How many frames that draw only a part of the window a temporary texture survives without being used.
const IDLE_FRAMES: u64 = 2;

/// Identifies a shader by the address of its source, which is never freed, or of its [`EffectProgram`].
type ShaderKey = usize;
type DrawKey = (
    ShaderKey,
    &'static str,
    &'static str,
    EffectBlend,
    wgpu::TextureFormat,
    Vec<wgpu::BindGroupLayoutEntry>,
);
type ComputeKey = (ShaderKey, &'static str, Vec<wgpu::BindGroupLayoutEntry>);

#[derive(Clone, PartialEq, Eq, Hash)]
enum PipelineKey {
    Draw(DrawKey),
    Compute(ComputeKey),
}

enum ShaderSource {
    Static(EffectShader),
    Program(Arc<EffectProgram>),
}

/// A pipeline that a step runs, with all that it takes to build it on any thread.
struct WantedPipeline {
    source: ShaderSource,
    key: PipelineKey,
}

#[derive(Clone)]
enum Pipeline {
    Draw(wgpu::RenderPipeline, wgpu::BindGroupLayout),
    Compute(wgpu::ComputePipeline, wgpu::BindGroupLayout),
}

/// The shaders of effects that one device compiled, for all renderers that use it.
#[derive(Default)]
pub(super) struct EffectPipelines {
    modules: FxHashMap<ShaderKey, Result<wgpu::ShaderModule, String>>,
    draws: FxHashMap<DrawKey, Result<Pipeline, String>>,
    computes: FxHashMap<ComputeKey, Result<Pipeline, String>>,
    /// What another thread builds.
    building: FxHashSet<PipelineKey>,
    /// The programs whose addresses the other fields use. The addresses can't be reused before they are dropped here.
    programs: FxHashMap<ShaderKey, sync::Weak<EffectProgram>>,
}

struct Upload {
    buffer: wgpu::Buffer,
    data: Vec<u8>,
    flushed: usize,
}

// The same buffer range can have different contents on the next frame.
// Only handles and ranges, not the values written there, identify the group.
type GroupKey = (wgpu::BindGroupLayout, Vec<Resource>);

/// GPU objects for backdrop effects, reused across frames.
pub(super) struct Effects {
    /// Whether the device can run compute shaders that write textures.
    supported: bool,
    vertex_storage: bool,
    /// Whether another thread can build a pipeline while this one draws. OpenGL has one context for both.
    builds_in_background: bool,
    warned_unsupported: bool,
    warned_unreadable: bool,
    pipelines: Arc<Mutex<EffectPipelines>>,
    sampler: Option<wgpu::Sampler>,
    views: FxHashMap<(wgpu::Texture, Option<u32>), wgpu::TextureView>,
    groups: FxHashMap<GroupKey, (wgpu::BindGroup, u64)>,
    uploads: Vec<Upload>,
    page: usize,
    alignment: usize,
    /// A copy of the frame. Only the parts below effects are kept up to date.
    snapshot: Option<wgpu::Texture>,
    pool: EffectTexturePool<EffectTexture, wgpu::Texture>,
    images: FxHashMap<*const EffectImage, CachedImage>,
}

struct CachedImage {
    owner: Weak<EffectImage>,
    texture: wgpu::Texture,
}

/// The frame that effects read and draw to.
pub(super) struct Frame<'a> {
    pub texture: &'a wgpu::Texture,
    pub view: &'a wgpu::TextureView,
    /// The format of `view`.
    pub view_format: wgpu::TextureFormat,
    /// The frame's size. The texture can be larger, and then the frame is in its top left corner.
    pub size: Size<DevicePixels>,
    /// The part of the frame to redraw. `None` is all of it.
    pub scissor: Option<Scissor>,
}

/// [`gpui::cover_effects`] with the regions that this renderer cuts with.
pub(super) fn cover_reads(
    scene: &Scene,
    regions: &[Bounds<DevicePixels>],
    size: Size<DevicePixels>,
) -> SmallVec<[Bounds<DevicePixels>; MAX_DAMAGE_REGIONS]> {
    let regions = regions.iter().map(|region| gpui::DamageRegion {
        left: region.left().0,
        top: region.top().0,
        right: region.right().0,
        bottom: region.bottom().0,
    });
    let size = [size.width.0 as u32, size.height.0 as u32];
    let covered = gpui::cover_effects(scene, regions, size);
    covered.into_iter().map(Bounds::from).collect()
}

/// The pixels in `scissor` that the effect may draw, or in the whole frame.
pub(super) fn effect_scissor_in(
    placed: &PlacedEffect,
    size: Size<DevicePixels>,
    scissor: Option<Scissor>,
) -> Option<[u32; 4]> {
    let (width, height) = (size.width.0 as u32, size.height.0 as u32);
    let drawn = effect_scissor(placed.effect.bounds, Some(&placed.clip), width, height)?;
    clip_scissor(drawn, scissor)
}

/// The part of a rectangle, given as x, y, width and height, that is in `scissor`.
pub(super) fn clip_scissor(
    [x, y, width, height]: [u32; 4],
    scissor: Option<Scissor>,
) -> Option<[u32; 4]> {
    let Some((clip_x, clip_y, clip_width, clip_height)) = scissor else {
        return Some([x, y, width, height]);
    };
    let (left, top) = (x.max(clip_x), y.max(clip_y));
    let right = (x + width).min(clip_x + clip_width);
    let bottom = (y + height).min(clip_y + clip_height);
    (left < right && top < bottom).then(|| [left, top, right - left, bottom - top])
}

/// Whether steps can sample a frame that is drawn in `view_format`, instead of a copy of it.
/// They place the frame by the size of the texture, so it has to fill all of it.
pub(super) fn can_sample(
    frame: &wgpu::Texture,
    view_format: wgpu::TextureFormat,
    size: Size<DevicePixels>,
) -> bool {
    frame.size() == texture_extent(size)
        && frame.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
        && !view_format.has_srgb_suffix()
}

fn texture_extent(size: Size<DevicePixels>) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: size.width.0 as u32,
        height: size.height.0 as u32,
        depth_or_array_layers: 1,
    }
}

/// Whether `effect` reads a copy of the frame. A step can't sample the frame while it draws to it.
pub(super) fn reads_copy(effect: &BackdropEffect, can_sample: bool) -> bool {
    effect
        .steps
        .iter()
        .any(|step| (!can_sample || step.target() == EffectTarget::Frame) && step.reads_frame())
}

/// The state of one effect while a group of effects runs.
struct Run<'a> {
    placed: &'a PlacedEffect,
    /// The snapshot that the steps read. Without it, they read the frame itself.
    copied: Option<wgpu::TextureView>,
    pipelines: Vec<Pipeline>,
    textures: Vec<wgpu::Texture>,
    next: usize,
    /// The part of the frame that changed since it was last copied to the snapshot.
    stale: Option<Bounds<ScaledPixels>>,
}

impl Run<'_> {
    fn step(&self) -> Option<&EffectStep> {
        self.placed.effect.steps.get(self.next)
    }

    fn sources<'a>(&'a self, frame: &'a wgpu::TextureView) -> Sources<'a> {
        Sources {
            pipeline: &self.pipelines[self.next],
            textures: &self.textures,
            frame_input: Some(self.copied.as_ref().unwrap_or(frame)),
            samples_frame: self.copied.is_none(),
            image: None,
        }
    }

    fn waits_for_copy(&self, step: &EffectStep) -> bool {
        step.reads_frame() && self.stale.is_some()
    }
}

/// What a step's bindings can refer to.
struct Sources<'a> {
    pipeline: &'a Pipeline,
    textures: &'a [wgpu::Texture],
    frame_input: Option<&'a wgpu::TextureView>,
    /// Whether `frame_input` is the frame itself, whose view must not be kept.
    samples_frame: bool,
    /// The image that the steps belong to.
    image: Option<&'a wgpu::Texture>,
}

#[derive(Eq, PartialEq, Hash)]
enum Resource {
    Texture(wgpu::TextureView),
    Sampler(wgpu::Sampler),
    Buffer(wgpu::Buffer, u64, u64),
}

/// Splits effects that follow each other into groups in which no effect reads what another draws.
pub(super) fn groups<'a, 'b>(
    effects: &'a [&'b PlacedEffect],
) -> impl Iterator<Item = &'a [&'b PlacedEffect]> {
    // Two effects can share a pixel at an edge even if their bounds don't meet.
    let pixels = |placed: &PlacedEffect| {
        let bounds = placed.effect.bounds;
        Bounds::from_corners(
            gpui::point(bounds.left().floor(), bounds.top().floor()),
            gpui::point(bounds.right().ceil(), bounds.bottom().ceil()),
        )
    };
    effect_groups(effects, move |placed, other| {
        pixels(placed).intersects(&pixels(other)) || placed.effect.shares_kept_image(&other.effect)
    })
}

impl Effects {
    pub(super) fn new(
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        pipelines: Arc<Mutex<EffectPipelines>>,
    ) -> Self {
        let flags = adapter.get_downlevel_capabilities().flags;
        let limits = device.limits();
        Self {
            // The limits are checked too because a WebGL2-limited device has no compute even if the adapter does.
            supported: flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
                && limits.max_compute_workgroups_per_dimension > 0
                && limits.max_storage_textures_per_shader_stage > 0,
            vertex_storage: flags.contains(wgpu::DownlevelFlags::VERTEX_STORAGE),
            builds_in_background: adapter.get_info().backend != wgpu::Backend::Gl,
            warned_unsupported: false,
            warned_unreadable: false,
            pipelines,
            sampler: None,
            views: Default::default(),
            groups: Default::default(),
            uploads: Vec::new(),
            page: 0,
            alignment: limits
                .min_uniform_buffer_offset_alignment
                .max(limits.min_storage_buffer_offset_alignment) as usize,
            snapshot: None,
            pool: EffectTexturePool::default(),
            images: Default::default(),
        }
    }

    /// Whether effects can be drawn over a frame with `usage`.
    pub(super) fn supports(&self, usage: wgpu::TextureUsages) -> bool {
        self.supported && usage.contains(wgpu::TextureUsages::COPY_SRC)
    }

    /// Whether effects can be drawn over `frame`. Says why not, once.
    pub(super) fn usable(&mut self, frame: &wgpu::Texture) -> bool {
        if !self.supported {
            if !std::mem::replace(&mut self.warned_unsupported, true) {
                log::warn!("the GPU has no compute shaders, so backdrop effects are not drawn");
            }
            return false;
        }
        if !self.supports(frame.usage()) {
            if !std::mem::replace(&mut self.warned_unreadable, true) {
                log::error!("the frame can't be read, so backdrop effects are not drawn");
            }
            return false;
        }
        true
    }

    pub(super) fn begin_frame(
        &mut self,
        device: &wgpu::Device,
        has_effects: bool,
        frame_to_read: Option<(&wgpu::Texture, Size<DevicePixels>)>,
    ) {
        let previous_frame = self.pool.frame();
        self.groups
            .retain(|_, (_, used)| has_effects && *used == previous_frame);
        self.uploads.retain_mut(|upload| {
            let used = !upload.data.is_empty();
            upload.data.clear();
            upload.flushed = 0;
            has_effects && used
        });
        self.page = 0;
        let images_count = self.images.len();
        let mut evicted = self.pool.begin_frame(IDLE_FRAMES);
        self.images
            .retain(|_, image| image.owner.strong_count() > 0);
        self.pipelines.lock().release_programs();
        if !has_effects {
            evicted |= self.pool.trim_unprotected();
        }
        if let Some((frame, size)) = frame_to_read {
            self.ensure_snapshot(device, frame, texture_extent(size));
        } else if self.snapshot.take().is_some() {
            self.clear_views();
        }
        if evicted || images_count != self.images.len() {
            self.clear_views();
        }
    }

    fn clear_views(&mut self) {
        self.groups.clear();
        self.views.clear();
    }

    /// How many groups of effects ran so far.
    #[cfg(all(test, not(target_family = "wasm")))]
    pub(super) fn runs(&self) -> u64 {
        self.pool.run()
    }

    /// Drops the temporary textures that the current frame didn't use. Only a frame that draws
    /// everything shows which ones are needed, but an idle window may not draw another one.
    pub(super) fn release_unused(&mut self) {
        if self.pool.release_unused() {
            self.clear_views();
        }
    }

    /// Drops the textures that are only needed while a frame is drawn.
    pub(super) fn release_temporaries(&mut self) {
        self.clear_views();
        self.uploads.clear();
        self.pool.clear();
        self.snapshot = None;
    }

    /// Forgets the images, whose steps may sit in an encoder that was never submitted.
    pub(super) fn discard_images(&mut self) {
        self.clear_views();
        self.images.clear();
    }

    /// Runs effects that don't overlap. Steps of the same kind share a pass.
    pub(super) fn run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame<'_>,
        group: &[&PlacedEffect],
    ) -> Result<()> {
        let first_page = self.page;
        self.pool.begin_run();
        let snapshot = self.snapshot.clone();
        let copied = snapshot.as_ref().map(|texture| self.view(texture, None));
        let can_sample = can_sample(frame.texture, frame.view_format, frame.size);
        let mut runs = Vec::new();
        for placed in group {
            let effect = &placed.effect;
            let prepared = self
                .prepare(
                    device,
                    queue,
                    encoder,
                    frame.view_format,
                    &effect.textures,
                    None,
                    &effect.steps,
                )
                .and_then(|pipelines| {
                    let textures = self.allocate(device, &effect.textures, &effect.steps)?;
                    let copied = copied.clone().filter(|_| reads_copy(effect, can_sample));
                    Ok(Run {
                        placed,
                        stale: copied.as_ref().map(|_| effect.bounds),
                        copied,
                        pipelines,
                        textures,
                        next: 0,
                    })
                });
            match prepared {
                Ok(run) => runs.push(run),
                Err(error) => log::error!("skipping a backdrop effect: {error:#}"),
            }
        }
        let mut result = Ok(());
        while runs.iter().any(|run| run.step().is_some()) {
            if let Some(snapshot) = &snapshot {
                copy_stale_areas(encoder, frame.texture, snapshot, &mut runs);
            }
            if let Err(error) = self
                .run_computes(device, encoder, frame.view, &mut runs)
                .and_then(|()| self.run_offscreen_draws(device, encoder, frame.view, &mut runs))
                .and_then(|()| self.run_frame_draws(device, encoder, frame, &mut runs))
            {
                result = Err(error);
                break;
            }
        }
        // All writes precede the frame's commands. Append across groups, including
        // steps recorded for images, and reuse offsets only after submission.
        for upload in self.uploads.iter_mut().take(self.page + 1).skip(first_page) {
            if upload.flushed < upload.data.len() {
                queue.write_buffer(
                    &upload.buffer,
                    upload.flushed as u64,
                    &upload.data[upload.flushed..],
                );
                upload.flushed = upload.data.len();
            }
        }
        if self.pool.end_run() {
            self.clear_views();
        }
        result
    }

    fn ensure_snapshot(
        &mut self,
        device: &wgpu::Device,
        frame: &wgpu::Texture,
        size: wgpu::Extent3d,
    ) {
        // Copies may differ in sRGB-ness, and reads must not decode: the shaders work on the stored values.
        let format = frame.format().remove_srgb_suffix();
        if let Some(snapshot) = &self.snapshot
            && snapshot.size() == size
            && snapshot.format() == format
        {
            return;
        }
        self.clear_views();
        self.snapshot = None;
        let snapshot = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("effect_snapshot"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.snapshot = Some(snapshot);
    }

    fn allocate(
        &mut self,
        device: &wgpu::Device,
        descriptions: &[EffectTexture],
        steps: &[EffectStep],
    ) -> Result<Vec<wgpu::Texture>> {
        let limit = device.limits().max_texture_dimension_2d;
        for description in descriptions {
            description.validate(limit)?;
        }
        let Self {
            pool,
            views,
            groups,
            ..
        } = self;
        let on_evict = || {
            groups.clear();
            views.clear();
        };
        let create = |description: EffectTexture| {
            let usage = effect_texture_usage(description.format);
            Ok(new_texture(device, &description, usage))
        };
        pool.allocate_slots(descriptions, steps, on_evict, create)
    }

    /// Checks `steps` and builds the pipelines and images that they need, so that encoding them can't fail.
    #[expect(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame_format: wgpu::TextureFormat,
        textures: &[EffectTexture],
        image: Option<EffectTexture>,
        steps: &[EffectStep],
    ) -> Result<Vec<Pipeline>> {
        let mut pipelines = Vec::with_capacity(steps.len());
        for step in steps {
            for binding in step.bindings() {
                match binding {
                    EffectBinding::Image(image) => {
                        self.prepare_image(device, queue, encoder, frame_format, image)?;
                    }
                    EffectBinding::Uniform(values) => anyhow::ensure!(
                        size_of_val(&**values) as u64
                            <= device.limits().max_uniform_buffer_binding_size,
                        "an effect uniform is too large"
                    ),
                    EffectBinding::Storage(values) => anyhow::ensure!(
                        size_of_val(&**values) as u64
                            <= device.limits().max_storage_buffer_binding_size,
                        "an effect storage buffer is too large"
                    ),
                    _ => {}
                }
            }
            let wanted = self.wanted(frame_format, textures, image, step)?;
            pipelines.push(wanted.pipeline(&self.pipelines, device)?);
        }
        Ok(pipelines)
    }

    /// Which pipeline a step runs.
    fn wanted(
        &self,
        frame_format: wgpu::TextureFormat,
        textures: &[EffectTexture],
        image: Option<EffectTexture>,
        step: &EffectStep,
    ) -> Result<WantedPipeline> {
        let entries = self.layout(step, textures, image)?;
        let offscreen_format = match step.target() {
            EffectTarget::Frame => None,
            EffectTarget::Texture { index, mip } => {
                let description = textures.get(index).context("no such effect texture")?;
                anyhow::ensure!(mip < description.mip_levels, "no such mip level");
                Some(description.format)
            }
            EffectTarget::Image => Some(image.context("no image to draw to")?.format),
            EffectTarget::Kept => Some(
                step.kept_image()
                    .context("a kept draw's last binding is a kept image")?
                    .texture
                    .format,
            ),
        };
        let (source, vertex, fragment, blend, area) = match step {
            EffectStep::Compute { shader, entry, .. } => {
                anyhow::ensure!(
                    !matches!(step.target(), EffectTarget::Frame | EffectTarget::Kept),
                    "a compute step can't write the frame or keep an image"
                );
                let source = ShaderSource::Static(*shader);
                let key = PipelineKey::Compute((source.key(), entry, entries));
                return Ok(WantedPipeline { source, key });
            }
            EffectStep::Draw {
                shader,
                vertex,
                fragment,
                blend,
                area,
                ..
            } => (ShaderSource::Static(*shader), vertex, fragment, blend, area),
            EffectStep::Program {
                program,
                vertex,
                fragment,
                blend,
                area,
                ..
            } => (
                ShaderSource::Program(program.clone()),
                vertex,
                fragment,
                blend,
                area,
            ),
        };
        let target_format = if let Some(format) = offscreen_format {
            anyhow::ensure!(
                effect_texture_usage(format).contains(wgpu::TextureUsages::RENDER_ATTACHMENT),
                "can't draw to a {format:?} effect texture"
            );
            texture_format(format)
        } else {
            anyhow::ensure!(area.is_some(), "a draw to the frame needs an area");
            frame_format
        };
        let key = PipelineKey::Draw((
            source.key(),
            vertex,
            fragment,
            *blend,
            target_format,
            entries,
        ));
        Ok(WantedPipeline { source, key })
    }

    /// Collects the pipelines of all steps, also of those that write the images.
    #[cfg(not(target_family = "wasm"))]
    fn collect_wanted(
        &self,
        device: &wgpu::Device,
        frame_format: wgpu::TextureFormat,
        textures: &[EffectTexture],
        image: Option<EffectTexture>,
        steps: &[EffectStep],
        wanted: &mut Vec<WantedPipeline>,
    ) -> Result<()> {
        let limit = device.limits().max_texture_dimension_2d;
        for texture in textures {
            texture.validate(limit)?;
        }
        for step in steps {
            for binding in step.bindings() {
                let EffectBinding::Image(image) = binding else {
                    continue;
                };
                image.texture.validate(limit)?;
                if let EffectContents::Steps { textures, steps } = &image.contents {
                    let image = Some(image.texture);
                    self.collect_wanted(device, frame_format, textures, image, steps, wanted)?;
                }
            }
            wanted.push(self.wanted(frame_format, textures, image, step)?);
        }
        Ok(())
    }

    /// Whether everything that `effect` runs is built, and how to build what nobody builds yet.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn state(
        &self,
        device: &wgpu::Device,
        frame_format: wgpu::TextureFormat,
        effect: &BackdropEffect,
    ) -> (gpui::EffectState, Option<gpui::EffectBuild>) {
        if !self.builds_in_background {
            return (gpui::EffectState::unsupported(), None);
        }
        let mut wanted = Vec::with_capacity(effect.steps.len());
        if let Err(error) = self.collect_wanted(
            device,
            frame_format,
            &effect.textures,
            None,
            &effect.steps,
            &mut wanted,
        ) {
            return (gpui::EffectState::Failed(format!("{error:#}").into()), None);
        }
        let mut pipelines = self.pipelines.lock();
        let mut missing = Vec::new();
        for wanted in wanted {
            match pipelines.get(&wanted.key) {
                Some(Ok(_)) => {}
                Some(Err(error)) => return (gpui::EffectState::Failed(error.into()), None),
                None => missing.push(wanted),
            }
        }
        if missing.is_empty() {
            return (gpui::EffectState::Ready, None);
        }
        missing.retain(|wanted| {
            pipelines.watch(&wanted.source);
            pipelines.building.insert(wanted.key.clone())
        });
        if missing.is_empty() {
            return (gpui::EffectState::Building, None);
        }
        let shared = Arc::clone(&self.pipelines);
        let device = device.clone();
        let build = move || {
            for wanted in missing {
                // The next frame asks for the error.
                _ = wanted.pipeline(&shared, &device);
            }
        };
        (gpui::EffectState::Building, Some(Box::new(build)))
    }

    fn prepare_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame_format: wgpu::TextureFormat,
        image: &Rc<EffectImage>,
    ) -> Result<()> {
        let key = Rc::as_ptr(image);
        if self.images.contains_key(&key) {
            return Ok(());
        }
        let description = image.texture;
        description.validate(device.limits().max_texture_dimension_2d)?;
        let texture = match &image.contents {
            EffectContents::Pixels(pixels) => {
                let [width, height] = description.size;
                let bytes_per_row = width * description.format.bytes_per_texel();
                anyhow::ensure!(
                    pixels.len() == bytes_per_row as usize * height as usize,
                    "an effect image has {} bytes, but its size is {width}x{height}",
                    pixels.len()
                );
                let description = EffectTexture {
                    mip_levels: 1,
                    ..description
                };
                let texture = new_texture(
                    device,
                    &description,
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                );
                queue.write_texture(
                    texture.as_image_copy(),
                    pixels,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes_per_row),
                        rows_per_image: Some(height),
                    },
                    texture.size(),
                );
                texture
            }
            EffectContents::Kept => {
                anyhow::ensure!(
                    description.mip_levels == 1,
                    "a kept image has one mip level"
                );
                let usage = effect_texture_usage(description.format);
                new_texture(device, &description, usage)
            }
            EffectContents::Steps { textures, steps } => {
                anyhow::ensure!(
                    steps.iter().all(|step| !step.reads_frame()
                        && !matches!(step.target(), EffectTarget::Frame | EffectTarget::Kept)),
                    "an effect image can't use the frame"
                );
                let pipelines = self.prepare(
                    device,
                    queue,
                    encoder,
                    frame_format,
                    textures,
                    Some(description),
                    steps,
                )?;
                let usage = effect_texture_usage(description.format);
                let texture = new_texture(device, &description, usage);
                let scope = self.pool.push_scope();
                let result = self
                    .allocate(device, textures, steps)
                    .and_then(|allocated| {
                        for (step, pipeline) in steps.iter().zip(&pipelines) {
                            let sources = Sources {
                                pipeline,
                                textures: &allocated,
                                frame_input: None,
                                samples_frame: false,
                                image: Some(&texture),
                            };
                            match step {
                                EffectStep::Compute { .. } => {
                                    let mut pass = encoder.begin_compute_pass(&Default::default());
                                    self.encode_compute(device, &mut pass, step, &sources)?;
                                }
                                EffectStep::Draw { .. } | EffectStep::Program { .. } => {
                                    self.draw_offscreen(device, encoder, step, &sources)?;
                                }
                            }
                        }
                        Ok(())
                    });
                self.pool.pop_scope(scope);
                result?;
                texture
            }
        };
        self.images.insert(
            key,
            CachedImage {
                owner: Rc::downgrade(image),
                texture,
            },
        );
        Ok(())
    }

    /// The bind group layout of a step. It is explicit because an automatic one leaves out the bindings that an entry
    /// point doesn't use, and then the step's resources don't match it.
    fn layout(
        &self,
        step: &EffectStep,
        textures: &[EffectTexture],
        image: Option<EffectTexture>,
    ) -> Result<Vec<wgpu::BindGroupLayoutEntry>> {
        let compute = matches!(step, EffectStep::Compute { .. });
        let format_of = |index: usize| -> Result<EffectFormat> {
            Ok(textures
                .get(index)
                .context("no such effect texture")?
                .format)
        };
        let sampled = |format: EffectFormat| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float {
                filterable: format != EffectFormat::R32Float,
            },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        step.resources()
            .iter()
            .enumerate()
            .map(|(binding, resource)| {
                let ty = match resource {
                    // The frame's formats are all filterable.
                    EffectBinding::Frame | EffectBinding::FramePixel => {
                        sampled(EffectFormat::Rgba8Unorm)
                    }
                    EffectBinding::Texture(index) => sampled(format_of(*index)?),
                    EffectBinding::TextureMip(index, mip) => {
                        let description = textures.get(*index).context("no such effect texture")?;
                        anyhow::ensure!(*mip < description.mip_levels, "no such mip level");
                        sampled(description.format)
                    }
                    EffectBinding::Image(image) => sampled(image.texture.format),
                    EffectBinding::LinearSampler => {
                        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
                    }
                    EffectBinding::Uniform(_) => buffer(wgpu::BufferBindingType::Uniform),
                    EffectBinding::Storage(_) => {
                        buffer(wgpu::BufferBindingType::Storage { read_only: true })
                    }
                    EffectBinding::Target => {
                        anyhow::ensure!(compute, "only compute steps can write a storage texture");
                        let format = match step.target() {
                            EffectTarget::Texture { index, .. } => format_of(index)?,
                            EffectTarget::Image => image.context("no image to write")?.format,
                            EffectTarget::Frame | EffectTarget::Kept => {
                                anyhow::bail!("only a compute step's target is a storage texture")
                            }
                        };
                        anyhow::ensure!(
                            format != EffectFormat::R8Unorm,
                            "an R8Unorm texture can't be written by a step"
                        );
                        wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: texture_format(format),
                            view_dimension: wgpu::TextureViewDimension::D2,
                        }
                    }
                };
                let visibility = if compute {
                    wgpu::ShaderStages::COMPUTE
                } else if matches!(ty, wgpu::BindingType::Buffer { ty, .. }
                    if ty == wgpu::BufferBindingType::Uniform || self.vertex_storage)
                {
                    wgpu::ShaderStages::VERTEX_FRAGMENT
                } else {
                    wgpu::ShaderStages::FRAGMENT
                };
                Ok(wgpu::BindGroupLayoutEntry {
                    binding: binding as u32,
                    visibility,
                    ty,
                    count: None,
                })
            })
            .collect()
    }

    fn run_computes(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::TextureView,
        runs: &mut [Run<'_>],
    ) -> Result<()> {
        let is_ready = |run: &Run<'_>| {
            run.step().is_some_and(|step| {
                matches!(step, EffectStep::Compute { .. }) && !run.waits_for_copy(step)
            })
        };
        if !runs.iter().any(is_ready) {
            return Ok(());
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("effect_compute"),
            timestamp_writes: None,
        });
        for run in runs {
            while is_ready(run) {
                let Some(step) = run.step() else { break };
                let sources = run.sources(frame);
                self.encode_compute(device, &mut pass, step, &sources)?;
                run.next += 1;
            }
        }
        Ok(())
    }

    fn encode_compute(
        &mut self,
        device: &wgpu::Device,
        pass: &mut wgpu::ComputePass<'_>,
        step: &EffectStep,
        sources: &Sources<'_>,
    ) -> Result<()> {
        let (EffectStep::Compute { workgroups, .. }, Pipeline::Compute(pipeline, layout)) =
            (step, sources.pipeline)
        else {
            anyhow::bail!("not a compute step");
        };
        let bind_group = self.bind_group(device, step, layout, sources)?;
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups[0], workgroups[1], 1);
        Ok(())
    }

    fn run_offscreen_draws(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::TextureView,
        runs: &mut [Run<'_>],
    ) -> Result<()> {
        for run in runs {
            while let Some(step) = run.step()
                && !matches!(step, EffectStep::Compute { .. })
                && step.target() != EffectTarget::Frame
                && !run.waits_for_copy(step)
            {
                let sources = run.sources(frame);
                self.draw_offscreen(device, encoder, step, &sources)?;
                run.next += 1;
            }
        }
        Ok(())
    }

    fn draw_offscreen(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        step: &EffectStep,
        sources: &Sources<'_>,
    ) -> Result<()> {
        let (EffectStep::Draw { target, area, .. } | EffectStep::Program { target, area, .. }) =
            step
        else {
            anyhow::bail!("not a draw");
        };
        let kept = step
            .kept_image()
            .and_then(|image| self.images.get(&Rc::as_ptr(image)))
            .map(|image| image.texture.clone());
        let (texture, mip) = match target {
            EffectTarget::Kept => (kept.as_ref().context("no kept image to draw to")?, 0),
            EffectTarget::Texture { index, mip } => (
                sources
                    .textures
                    .get(*index)
                    .context("no such effect texture")?,
                *mip,
            ),
            EffectTarget::Image => (sources.image.context("no image to draw to")?, 0),
            EffectTarget::Frame => anyhow::bail!("not an offscreen draw"),
        };
        let view = self.view(texture, Some(mip));
        let load = match area {
            Some(_) => wgpu::LoadOp::Load,
            None => wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        };
        let mut pass = effect_render_pass(encoder, &view, load);
        let width = (texture.width() >> mip).max(1);
        let height = (texture.height() >> mip).max(1);
        let scissor = match area {
            Some(area) => effect_scissor(*area, None, width, height),
            None => Some([0, 0, width, height]),
        };
        match scissor {
            Some(scissor) => self.encode_draw(device, &mut pass, step, scissor, sources),
            None => Ok(()),
        }
    }

    fn run_frame_draws(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame<'_>,
        runs: &mut [Run<'_>],
    ) -> Result<()> {
        let is_ready = |run: &Run<'_>| {
            run.step().is_some_and(|step| {
                step.target() == EffectTarget::Frame && !run.waits_for_copy(step)
            })
        };
        if !runs.iter().any(is_ready) {
            return Ok(());
        }
        let mut pass = effect_render_pass(encoder, frame.view, wgpu::LoadOp::Load);
        let Size { width, height } = frame.size.map(|side| side.0 as f32);
        pass.set_viewport(0.0, 0.0, width, height, 0.0, 1.0);
        for run in runs {
            while is_ready(run) {
                let Some(step) = run.step() else { break };
                let (EffectStep::Draw {
                    area: Some(area), ..
                }
                | EffectStep::Program {
                    area: Some(area), ..
                }) = step
                else {
                    anyhow::bail!("only draws with an area can target the frame");
                };
                let area = *area;
                let scissor = effect_scissor(
                    area,
                    Some(&run.placed.clip),
                    frame.size.width.0 as u32,
                    frame.size.height.0 as u32,
                )
                .and_then(|drawn| clip_scissor(drawn, frame.scissor));
                if let Some(scissor) = scissor {
                    let sources = run.sources(frame.view);
                    self.encode_draw(device, &mut pass, step, scissor, &sources)?;
                    if run.copied.is_some() {
                        run.stale = Some(run.stale.map_or(area, |stale| stale.union(&area)));
                    }
                }
                run.next += 1;
            }
        }
        Ok(())
    }

    fn encode_draw(
        &mut self,
        device: &wgpu::Device,
        pass: &mut wgpu::RenderPass<'_>,
        step: &EffectStep,
        [x, y, width, height]: [u32; 4],
        sources: &Sources<'_>,
    ) -> Result<()> {
        let (vertices, instances) = match step {
            EffectStep::Draw { vertices, .. } => (vertices, 0..1),
            EffectStep::Program {
                vertices,
                instances,
                ..
            } => (vertices, instances.clone()),
            EffectStep::Compute { .. } => anyhow::bail!("not a draw"),
        };
        let Pipeline::Draw(pipeline, layout) = sources.pipeline else {
            anyhow::bail!("not a draw");
        };
        let bind_group = self.bind_group(device, step, layout, sources)?;
        pass.set_pipeline(pipeline);
        pass.set_scissor_rect(x, y, width, height);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(vertices.clone(), instances);
        Ok(())
    }

    fn bind_group(
        &mut self,
        device: &wgpu::Device,
        step: &EffectStep,
        layout: &wgpu::BindGroupLayout,
        sources: &Sources<'_>,
    ) -> Result<wgpu::BindGroup> {
        let resources = step
            .resources()
            .iter()
            .map(|binding| self.resolve(device, binding, step.target(), sources))
            .collect::<Result<Vec<_>>>()?;
        let key = (layout.clone(), resources);
        let frame = self.pool.frame();
        if let Some((group, used)) = self.groups.get_mut(&key) {
            *used = frame;
            return Ok(group.clone());
        }
        let entries: Vec<_> = key
            .1
            .iter()
            .enumerate()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: match resource {
                    Resource::Texture(view) => wgpu::BindingResource::TextureView(view),
                    Resource::Sampler(sampler) => wgpu::BindingResource::Sampler(sampler),
                    Resource::Buffer(buffer, offset, size) => {
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer,
                            offset: *offset,
                            size: NonZeroU64::new(*size),
                        })
                    }
                },
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("effect_bind_group"),
            layout,
            entries: &entries,
        });
        if !(sources.samples_frame && step.reads_frame()) {
            self.groups.insert(key, (group.clone(), frame));
        }
        Ok(group)
    }

    fn view(&mut self, texture: &wgpu::Texture, mip: Option<u32>) -> wgpu::TextureView {
        self.views
            .entry((texture.clone(), mip))
            .or_insert_with(|| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: mip.unwrap_or(0),
                    mip_level_count: mip.map(|_| 1),
                    ..Default::default()
                })
            })
            .clone()
    }

    fn upload(&mut self, device: &wgpu::Device, values: &[f32], size: usize) -> Resource {
        let mut offset = 0;
        if let Some(upload) = self.uploads.get(self.page) {
            offset = upload.data.len().next_multiple_of(self.alignment);
            if offset != 0 && (offset + size) as u64 > upload.buffer.size() {
                self.page += 1;
                offset = 0;
            }
        }
        if self
            .uploads
            .get(self.page)
            .is_none_or(|upload| upload.buffer.size() < size as u64)
        {
            if self.page < self.uploads.len() {
                self.groups.clear();
                self.uploads.truncate(self.page);
            }
            self.uploads.push(Upload {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("effect_buffer"),
                    size: (64 * 1024).max(size as u64),
                    usage: wgpu::BufferUsages::UNIFORM
                        | wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                data: Vec::new(),
                flushed: 0,
            });
        }
        let upload = &mut self.uploads[self.page];
        upload.data.resize(offset, 0);
        upload.data.extend_from_slice(bytemuck::cast_slice(values));
        upload.data.resize(offset + size, 0);
        Resource::Buffer(upload.buffer.clone(), offset as u64, size as u64)
    }

    fn resolve(
        &mut self,
        device: &wgpu::Device,
        binding: &EffectBinding,
        target: EffectTarget,
        sources: &Sources<'_>,
    ) -> Result<Resource> {
        let texture = |index: usize| {
            sources
                .textures
                .get(index)
                .context("no such effect texture")
        };
        Ok(match binding {
            EffectBinding::Frame | EffectBinding::FramePixel => Resource::Texture(
                sources
                    .frame_input
                    .context("the frame isn't available")?
                    .clone(),
            ),
            EffectBinding::Texture(index) => Resource::Texture(self.view(texture(*index)?, None)),
            EffectBinding::TextureMip(index, mip) => {
                Resource::Texture(self.view(texture(*index)?, Some(*mip)))
            }
            EffectBinding::Image(image) => {
                let texture = self
                    .images
                    .get(&Rc::as_ptr(image))
                    .context("effect image wasn't prepared")?
                    .texture
                    .clone();
                Resource::Texture(self.view(&texture, None))
            }
            EffectBinding::Target => match target {
                EffectTarget::Texture { index, mip } => {
                    Resource::Texture(self.view(texture(index)?, Some(mip)))
                }
                EffectTarget::Image => Resource::Texture(
                    self.view(sources.image.context("no image to write")?, Some(0)),
                ),
                EffectTarget::Frame | EffectTarget::Kept => {
                    anyhow::bail!("only a compute step's target is a storage texture")
                }
            },
            EffectBinding::LinearSampler => Resource::Sampler(
                self.sampler
                    .get_or_insert_with(|| {
                        device.create_sampler(&wgpu::SamplerDescriptor {
                            label: Some("effect_sampler"),
                            mag_filter: wgpu::FilterMode::Linear,
                            min_filter: wgpu::FilterMode::Linear,
                            mipmap_filter: wgpu::MipmapFilterMode::Linear,
                            ..Default::default()
                        })
                    })
                    .clone(),
            ),
            EffectBinding::Uniform(values) => self.upload(
                device,
                values,
                size_of_val(&**values).max(1).next_multiple_of(16),
            ),
            EffectBinding::Storage(values) => {
                self.upload(device, values, size_of_val(&**values).max(4))
            }
        })
    }
}

impl ShaderSource {
    fn key(&self) -> ShaderKey {
        match self {
            Self::Static(shader) => shader.source.as_ptr() as usize,
            Self::Program(program) => Arc::as_ptr(program) as usize,
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Static(shader) => shader.label,
            Self::Program(program) => &program.label,
        }
    }

    fn wgsl(&self, device: &wgpu::Device) -> &str {
        match self {
            Self::Static(shader) => match shader.half_source {
                Some(half) if device.features().contains(wgpu::Features::SHADER_F16) => half,
                _ => shader.source,
            },
            Self::Program(program) => &program.source,
        }
    }
}

impl EffectPipelines {
    fn get(&self, key: &PipelineKey) -> Option<&Result<Pipeline, String>> {
        match key {
            PipelineKey::Draw(key) => self.draws.get(key),
            PipelineKey::Compute(key) => self.computes.get(key),
        }
    }

    /// Remembers whose address `source` uses, to drop what is built from it later.
    fn watch(&mut self, source: &ShaderSource) {
        if let ShaderSource::Program(program) = source {
            self.programs
                .entry(source.key())
                .or_insert_with(|| Arc::downgrade(program));
        }
    }

    /// Drops what was built from programs that are gone.
    fn release_programs(&mut self) {
        let Self {
            modules,
            draws,
            computes: _,
            building,
            programs,
        } = self;
        programs.retain(|key, program| {
            let used = program.strong_count() > 0;
            if !used {
                modules.remove(key);
                draws.retain(|draw, _| draw.0 != *key);
                building
                    .retain(|wanted| !matches!(wanted, PipelineKey::Draw(draw) if draw.0 == *key));
            }
            used
        });
    }
}

impl WantedPipeline {
    /// Returns the pipeline, and builds it if it doesn't exist. Other threads can use the cache meanwhile.
    fn pipeline(
        self,
        pipelines: &Mutex<EffectPipelines>,
        device: &wgpu::Device,
    ) -> Result<Pipeline> {
        if let Some(pipeline) = pipelines.lock().get(&self.key) {
            return pipeline.clone().map_err(anyhow::Error::msg);
        }
        let pipeline = self
            .module(pipelines, device)
            .and_then(|module| match &self.key {
                PipelineKey::Draw(key) => draw_pipeline(device, self.source.label(), &module, key),
                PipelineKey::Compute(key) => {
                    compute_pipeline(device, self.source.label(), &module, key)
                }
            });
        let mut pipelines = pipelines.lock();
        pipelines.watch(&self.source);
        pipelines.building.remove(&self.key);
        match self.key {
            PipelineKey::Draw(key) => pipelines.draws.insert(key, pipeline.clone()),
            PipelineKey::Compute(key) => pipelines.computes.insert(key, pipeline.clone()),
        };
        pipeline.map_err(anyhow::Error::msg)
    }

    fn module(
        &self,
        pipelines: &Mutex<EffectPipelines>,
        device: &wgpu::Device,
    ) -> Result<wgpu::ShaderModule, String> {
        let key = self.source.key();
        if let Some(module) = pipelines.lock().modules.get(&key) {
            return module.clone();
        }
        let label = self.source.label();
        let module = checked(device, || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(self.source.wgsl(device).into()),
            })
        })
        .map_err(|error| format!("{label}: {error}"));
        pipelines.lock().modules.insert(key, module.clone());
        module
    }
}

fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    (_, entry, entries): &ComputeKey,
) -> Result<Pipeline, String> {
    checked(device, || {
        let (layout, bindings) = pipeline_layout(device, entries);
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        Pipeline::Compute(pipeline, bindings)
    })
    .map_err(|error| format!("{label}: {entry}: {error}"))
}

fn draw_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    (_, vertex, fragment, blend, format, entries): &DrawKey,
) -> Result<Pipeline, String> {
    checked(device, || {
        let (layout, bindings) = pipeline_layout(device, entries);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(fragment),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(vertex),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fragment),
                targets: &[Some(wgpu::ColorTargetState {
                    format: *format,
                    blend: match blend {
                        EffectBlend::Replace => None,
                        EffectBlend::SourceOver => {
                            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING)
                        }
                    },
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Pipeline::Draw(pipeline, bindings)
    })
    .map_err(|error| format!("{label}: {fragment}: {error}"))
}

/// Creates a GPU object and returns why it is invalid, so that a bad shader only loses its effect. Browsers report
/// errors later, so there they go to the device's error handler.
fn checked<T>(device: &wgpu::Device, create: impl FnOnce() -> T) -> Result<T, String> {
    #[cfg(not(target_family = "wasm"))]
    {
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let created = create();
        // Scopes are popped in the reverse of the order they were pushed in.
        let validation = gpui::block_on(validation.pop());
        let internal = gpui::block_on(internal.pop());
        match validation.or(internal) {
            Some(error) => Err(error.to_string()),
            None => Ok(created),
        }
    }
    #[cfg(target_family = "wasm")]
    {
        _ = device;
        Ok(create())
    }
}

fn pipeline_layout(
    device: &wgpu::Device,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> (wgpu::PipelineLayout, wgpu::BindGroupLayout) {
    let bindings = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("effect_bindings"),
        entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("effect_pipeline_layout"),
        bind_group_layouts: &[Some(&bindings)],
        immediate_size: 0,
    });
    (layout, bindings)
}

fn copy_stale_areas(
    encoder: &mut wgpu::CommandEncoder,
    frame: &wgpu::Texture,
    snapshot: &wgpu::Texture,
    runs: &mut [Run<'_>],
) {
    let needs_copy = |run: &Run<'_>| {
        run.stale.is_some()
            && effect_steps_read_frame_before_write(&run.placed.effect.steps[run.next..])
    };
    for run in runs {
        if !needs_copy(run) {
            continue;
        }
        let Some(area) = run.stale.take() else {
            continue;
        };
        let Some([x, y, width, height]) =
            effect_scissor(area, None, snapshot.width(), snapshot.height())
        else {
            continue;
        };
        let at = |texture| wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d { x, y, z: 0 },
            aspect: wgpu::TextureAspect::All,
        };
        encoder.copy_texture_to_texture(
            at(frame),
            at(snapshot),
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }
}

fn effect_render_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("effect_pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        ..Default::default()
    })
}

fn effect_texture_usage(format: EffectFormat) -> wgpu::TextureUsages {
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING;
    if matches!(format, EffectFormat::Rgba8Unorm | EffectFormat::Rgba16Float) {
        usage |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    if format != EffectFormat::R8Unorm {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    usage
}

fn texture_format(format: EffectFormat) -> wgpu::TextureFormat {
    match format {
        EffectFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        EffectFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        EffectFormat::R32Float => wgpu::TextureFormat::R32Float,
        EffectFormat::R8Unorm => wgpu::TextureFormat::R8Unorm,
    }
}

fn new_texture(
    device: &wgpu::Device,
    description: &EffectTexture,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    let [width, height] = description.size;
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("effect_texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: description.mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: texture_format(description.format),
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use gpui::{
        ContentMask, EffectState, PlatformAtlas as _, PlatformHeadlessRenderer as _, Scene,
        test_effects,
    };
    use std::rc::Rc;

    const SIZE: [u32; 2] = [64, 64];
    const RED: [u8; 4] = [0, 0, 255, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const BLUE: [u8; 4] = [255, 0, 0, 255];
    const CYAN: [u8; 4] = [255, 255, 0, 255];

    fn size() -> Size<DevicePixels> {
        gpui::size(DevicePixels(64), DevicePixels(64))
    }

    fn quad(x: f32, y: f32, width: f32, height: f32, color: gpui::Hsla) -> gpui::Quad {
        let bounds = Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
        };
        gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            ..Default::default()
        }
    }

    fn paint(scene: &mut Scene, effect: BackdropEffect, clip_width: f32) {
        let clip = ContentMask {
            bounds: quad(0., 0., clip_width, 64., gpui::red()).bounds,
        };
        scene.insert_primitive(gpui::PaintCustom::backdrop_effect(Rc::new(effect), clip));
    }

    fn pixel(image: &gpui::BgraImage, x: usize, y: usize) -> [u8; 4] {
        image.pixels()[y * 64 + x]
    }

    fn scene(color: gpui::Hsla, clip_width: f32) -> Scene {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., color));
        paint(
            &mut scene,
            test_effects::inversion([8., 8., 48., 48.], SIZE),
            clip_width,
        );
        scene.insert_primitive(quad(24., 24., 16., 16., gpui::rgb(0x00ff00).into()));
        scene.finish();
        scene
    }

    #[test]
    fn offscreen_draws_require_render_attachments() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let area = [0., 0., 64., 64.];
        let mut effect = test_effects::inversion(area, SIZE);
        let EffectStep::Draw { target, .. } = &mut effect.steps[0] else {
            unreachable!()
        };
        *target = EffectTarget::Texture { index: 0, mip: 0 };

        for (format, drawable) in [
            (EffectFormat::R8Unorm, false),
            (EffectFormat::R32Float, false),
            (EffectFormat::Rgba8Unorm, true),
            (EffectFormat::Rgba16Float, true),
        ] {
            let mut image = test_effects::green_image();
            Rc::get_mut(&mut image).unwrap().texture.format = format;
            let device = &renderer.context.device;
            let prepared = renderer.core.effects.prepare(
                device,
                &renderer.context.queue,
                &mut device.create_command_encoder(&Default::default()),
                renderer.core.target_format,
                &[image.texture],
                None,
                &effect.steps,
            );
            assert_eq!(prepared.is_ok(), drawable, "{format:?}");

            let mut scene = Scene::default();
            scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
            paint(&mut scene, test_effects::image_over(image, area, SIZE), 64.);
            scene.finish();
            let frame = renderer.render_scene_to_image(&scene, size())?;
            assert_eq!(pixel(&frame, 32, 32), if drawable { GREEN } else { RED });
        }
        Ok(())
    }

    #[test]
    fn effects_keep_the_drawing_order_and_their_clip() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let image = renderer.render_scene_to_image(&scene(gpui::red(), 48.), size())?;
        assert_eq!(pixel(&image, 2, 2), RED);
        assert_eq!(pixel(&image, 12, 12), CYAN);
        assert_eq!(pixel(&image, 32, 32), GREEN);
        assert_eq!(pixel(&image, 47, 12), CYAN);
        assert_eq!(pixel(&image, 48, 12), RED);
        Ok(())
    }

    #[test]
    fn effect_bindings_follow_steps_groups_and_frames() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let bounds = quad(0., 0., 64., 64., gpui::red()).bounds;
        let draw = |target, area, red, values: Vec<f32>| EffectStep::Draw {
            shader: EffectShader {
                label: "effect_bindings",
                half_source: None,
                source: "
                    @group(0) @binding(0) var<uniform> p: vec4f;
                    @group(0) @binding(1) var<storage, read> s: array<f32>;
                    @vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                        return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
                    }
                    @fragment fn fragment() -> @location(0) vec4f {
                        let n = arrayLength(&s);
                        return vec4f(p.x, s[n - 1u], f32(n != u32(p.y)) + p.z, 1.);
                    }
                ",
            },
            vertex: "vertex",
            fragment: "fragment",
            bindings: vec![
                EffectBinding::Uniform(Rc::from([red, values.len().max(1) as f32])),
                EffectBinding::Storage(values.into()),
            ],
            target,
            blend: EffectBlend::Replace,
            vertices: 0..3,
            area,
        };
        let image = Rc::new(EffectImage {
            texture: EffectTexture {
                size: [1, 1],
                format: EffectFormat::Rgba8Unorm,
                mip_levels: 1,
            },
            contents: EffectContents::Steps {
                textures: vec![],
                steps: vec![draw(EffectTarget::Image, None, 0., vec![1.])],
            },
        });
        let band = |x| Some(quad(x, 0., 16., 64., gpui::red()).bounds);
        let frame = EffectTarget::Frame;
        for (height, count, red) in [(64, 3, 1.), (64, 3, 0.), (80, 16385, 1.), (64, 2, 0.)] {
            if height == 80 {
                renderer.core.effects.pool.bytes_limit = 1;
            }
            let size = gpui::size(DevicePixels(64), DevicePixels(height));
            let dimensions = [64, height as u32];
            let mut scene = Scene::default();
            let mut effect =
                test_effects::image_over(image.clone(), [0., 0., 16., 64.], dimensions);
            effect.bounds = bounds;
            effect
                .steps
                .push(draw(frame, band(16.), red, vec![1. - red; count]));
            effect.steps.push(draw(frame, band(32.), 1., vec![]));
            paint(&mut scene, effect, 64.);
            paint(
                &mut scene,
                BackdropEffect {
                    bounds,
                    textures: vec![],
                    steps: vec![draw(frame, band(48.), 0., vec![0., 1.])],
                },
                64.,
            );
            paint(
                &mut scene,
                test_effects::channel_rotation([0., 0., 64., 64.], dimensions),
                64.,
            );
            scene.finish();
            let rendered = renderer.render_scene_to_image(&scene, size)?;
            for (x, expected) in [
                (8, RED),
                (24, if red == 1. { BLUE } else { RED }),
                (40, BLUE),
                (56, RED),
            ] {
                assert_eq!(pixel(&rendered, x, 32), expected);
            }
            assert_eq!(renderer.render_scene_to_image(&scene, size)?, rendered);
            if height == 80 {
                renderer.core.effects.discard_images();
                assert!(renderer.core.effects.groups.is_empty());
                assert_eq!(renderer.render_scene_to_image(&scene, size)?, rendered);
                renderer.core.effects.release_temporaries();
                assert!(renderer.core.effects.views.is_empty());
                assert_eq!(renderer.render_scene_to_image(&scene, size)?, rendered);
            }
        }
        Ok(())
    }

    #[test]
    fn compute_steps_and_images_draw() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let image = test_effects::green_image();
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        paint(
            &mut scene,
            test_effects::channel_rotation([0., 0., 32., 64.], SIZE),
            64.,
        );
        paint(
            &mut scene,
            test_effects::image_over(image, [32., 0., 32., 64.], SIZE),
            64.,
        );
        scene.finish();
        for _ in 0..2 {
            let rendered = renderer.render_scene_to_image(&scene, size())?;
            assert_eq!(pixel(&rendered, 16, 32), BLUE);
            assert_eq!(pixel(&rendered, 48, 32), GREEN);
        }
        Ok(())
    }

    #[test]
    fn a_kept_image_holds_the_frame_of_the_effect_that_wrote_it() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let kept = test_effects::kept_image(SIZE);
        for (color, inverted) in [(gpui::red(), CYAN), (gpui::blue(), [0, 255, 255, 255])] {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(0., 0., 64., 64., color));
            paint(&mut scene, test_effects::keep(kept.clone()), 64.);
            scene.insert_primitive(quad(0., 0., 64., 64., gpui::rgb(0x00ff00).into()));
            paint(
                &mut scene,
                test_effects::image_over(kept.clone(), [32., 0., 32., 64.], SIZE),
                64.,
            );
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, size())?;
            assert_eq!(pixel(&image, 16, 32), GREEN);
            assert_eq!(pixel(&image, 48, 32), inverted);
        }
        Ok(())
    }

    #[test]
    fn a_disjoint_compute_effect_reads_the_kept_image_an_earlier_effect_wrote() -> anyhow::Result<()>
    {
        const READ_KEPT_COMPUTE: EffectShader = EffectShader {
            label: "read_kept_compute",
            half_source: None,
            source: "
                @group(0) @binding(0) var kept: texture_2d<f32>;
                @group(0) @binding(1) var out: texture_storage_2d<rgba8unorm, write>;
                @compute @workgroup_size(1, 1, 1)
                fn copy(@builtin(global_invocation_id) id: vec3u) {
                    textureStore(out, vec2i(id.xy), textureLoad(kept, vec2i(8, 32), 0));
                }
            ",
        };
        const COPY_OUT: EffectShader = EffectShader {
            label: "copy_out",
            half_source: None,
            source: "
                @group(0) @binding(0) var src: texture_2d<f32>;
                @vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                    return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
                }
                @fragment fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
                    return textureLoad(src, vec2i(at.xy), 0);
                }
            ",
        };
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let kept = test_effects::kept_image(SIZE);
        let mut writer = test_effects::keep(kept.clone());
        writer.bounds = pixels(0., 0., 16., 64.);
        if let Some(EffectStep::Draw { area, .. }) = writer.steps.first_mut() {
            *area = Some(pixels(0., 0., 16., 64.));
        }
        let reader = BackdropEffect {
            bounds: pixels(48., 0., 16., 64.),
            textures: vec![EffectTexture {
                size: SIZE,
                format: EffectFormat::Rgba8Unorm,
                mip_levels: 1,
            }],
            steps: vec![
                EffectStep::Compute {
                    shader: READ_KEPT_COMPUTE,
                    entry: "copy",
                    bindings: vec![EffectBinding::Image(kept), EffectBinding::Target],
                    target: EffectTarget::Texture { index: 0, mip: 0 },
                    workgroups: [64, 64],
                },
                EffectStep::Draw {
                    shader: COPY_OUT,
                    vertex: "vertex",
                    fragment: "fragment",
                    bindings: vec![EffectBinding::Texture(0)],
                    target: EffectTarget::Frame,
                    blend: EffectBlend::Replace,
                    vertices: 0..3,
                    area: Some(pixels(48., 0., 16., 64.)),
                },
            ],
        };
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        paint(&mut scene, writer, 64.);
        paint(&mut scene, reader, 64.);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, size())?;
        assert_eq!(pixel(&image, 56, 32), CYAN);
        Ok(())
    }

    #[test]
    fn subpixel_text_covers_a_frame_that_an_effect_cleared() -> anyhow::Result<()> {
        const TEXT_GROUP: EffectShader = EffectShader {
            label: "text_group",
            half_source: None,
            source: "
                @group(0) @binding(0) var frame: texture_2d<f32>;
                @vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                    return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
                }
                @fragment fn clear() -> @location(0) vec4f {
                    return vec4f(0.);
                }
                @fragment fn over_white(@builtin(position) at: vec4f) -> @location(0) vec4f {
                    let text = textureLoad(frame, vec2i(at.xy), 0);
                    return text + vec4f(1. - text.a);
                }
            ",
        };
        let mut renderer = WgpuHeadlessRenderer::new()?;
        if !renderer.core.dual_source_blending {
            return Ok(());
        }
        let key = gpui::RenderGlyphParams {
            font_id: gpui::FontId(0),
            glyph_id: gpui::GlyphId(1),
            font_size: gpui::px(16.),
            subpixel_variant: Default::default(),
            scale_factor: 1.,
            is_emoji: false,
            subpixel_rendering: true,
            dilation: 0,
        };
        let tile = renderer
            .core
            .atlas
            .get_or_insert_with(key.into(), &mut || {
                let size = gpui::size(DevicePixels(16), DevicePixels(16));
                Ok(Some((size, vec![255; 16 * 16 * 4].into())))
            })?
            .context("no glyph tile")?;
        let area = quad(0., 0., 64., 64., gpui::red()).bounds;
        let draw = |fragment, bindings| BackdropEffect {
            bounds: area,
            textures: vec![],
            steps: vec![EffectStep::Draw {
                shader: TEXT_GROUP,
                vertex: "vertex",
                fragment,
                bindings,
                target: EffectTarget::Frame,
                blend: EffectBlend::Replace,
                vertices: 0..3,
                area: Some(area),
            }],
        };
        for is_cleared in [false, true] {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(0., 0., 64., 64., gpui::white()));
            if is_cleared {
                paint(&mut scene, draw("clear", vec![]), 64.);
            }
            let bounds = quad(16., 16., 16., 16., gpui::red()).bounds;
            for (x, color) in [(16., gpui::black()), (32., gpui::black().opacity(0.5))] {
                let bounds = Bounds {
                    origin: gpui::point(ScaledPixels(x), bounds.origin.y),
                    ..bounds
                };
                scene.insert_primitive(gpui::SubpixelSprite {
                    order: 0,
                    pad: 0,
                    bounds,
                    content_mask: ContentMask { bounds },
                    color,
                    tile,
                    transformation: gpui::TransformationMatrix::unit(),
                });
            }
            if is_cleared {
                paint(
                    &mut scene,
                    draw("over_white", vec![EffectBinding::Frame]),
                    64.,
                );
            }
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, size())?;
            assert_eq!(pixel(&image, 8, 24), [255; 4], "{is_cleared}");
            assert_eq!(pixel(&image, 24, 24), [0, 0, 0, 255], "{is_cleared}");
            let [blue, green, red, alpha] = pixel(&image, 40, 24);
            assert_eq!(alpha, 255, "{is_cleared}");
            for channel in [blue, green, red] {
                assert!((126..=129).contains(&channel), "{is_cleared}: {channel}");
            }
        }
        Ok(())
    }

    #[test]
    fn r32_effect_textures_are_valid_compute_targets() -> anyhow::Result<()> {
        const WRITE_R32: EffectShader = EffectShader {
            label: "test_write_r32",
            source: "
                @group(0) @binding(0) var target_texture: texture_storage_2d<r32float, write>;

                @compute @workgroup_size(8, 8)
                fn write_r32(@builtin(global_invocation_id) id: vec3<u32>) {
                    textureStore(target_texture, id.xy, vec4<f32>(1.0, 0.0, 0.0, 1.0));
                }
            ",
            half_source: None,
        };
        let mut scene = Scene::default();
        paint(
            &mut scene,
            BackdropEffect {
                bounds: pixels(0., 0., 64., 64.),
                textures: vec![EffectTexture {
                    size: SIZE,
                    format: EffectFormat::R32Float,
                    mip_levels: 1,
                }],
                steps: vec![EffectStep::Compute {
                    shader: WRITE_R32,
                    entry: "write_r32",
                    bindings: vec![EffectBinding::Target],
                    target: EffectTarget::Texture { index: 0, mip: 0 },
                    workgroups: SIZE.map(|side| side.div_ceil(8)),
                }],
            },
            64.,
        );
        scene.finish();
        let mut renderer = WgpuHeadlessRenderer::new()?;
        renderer.render_scene_to_image(&scene, size())?;
        Ok(())
    }

    fn pixels(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: gpui::size(ScaledPixels(width), ScaledPixels(height)),
        }
    }

    #[test]
    fn an_effect_image_that_failed_to_allocate_is_drawn_later() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::with_own_device()?;
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        paint(
            &mut scene,
            test_effects::image_over(test_effects::green_image(), [32., 0., 32., 64.], SIZE),
            64.,
        );
        scene.finish();
        renderer.render_scene_to_image(&scene, size())?;

        // wgpu returns a texture like this one when it runs out of memory, too.
        let description = EffectTexture {
            size: SIZE,
            format: EffectFormat::Rgba8Unorm,
            mip_levels: 1,
        };
        let failed = new_texture(
            &renderer.context.device,
            &description,
            wgpu::TextureUsages::empty(),
        );
        assert!(renderer.check_gpu_errors().is_err());
        renderer.render_scene_to_image(&scene, size())?;
        for image in renderer.core.effects.images.values_mut() {
            image.texture = failed.clone();
        }

        assert!(renderer.render_scene_to_image(&scene, size()).is_err());
        let rendered = renderer.render_scene_to_image(&scene, size())?;
        assert_eq!(pixel(&rendered, 48, 32), GREEN);
        Ok(())
    }

    #[test]
    fn only_effects_that_read_the_frame_keep_a_snapshot() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut image_only = Scene::default();
        paint(
            &mut image_only,
            test_effects::image_over(test_effects::green_image(), [0., 0., 64., 64.], SIZE),
            64.,
        );
        image_only.finish();

        let mut mixed = Scene::default();
        paint(
            &mut mixed,
            test_effects::image_over(test_effects::green_image(), [0., 0., 64., 64.], SIZE),
            64.,
        );
        paint(
            &mut mixed,
            test_effects::inversion([0., 0., 32., 64.], SIZE),
            64.,
        );
        mixed.finish();

        let magenta = [255, 0, 255, 255];
        for (scene, reads_frame, left) in [
            (&image_only, false, GREEN),
            (&mixed, true, magenta),
            (&image_only, false, GREEN),
        ] {
            let image = renderer.render_scene_to_image(scene, size())?;
            assert_eq!(renderer.core.effects.snapshot.is_some(), reads_frame);
            assert_eq!(pixel(&image, 48, 32), GREEN);
            assert_eq!(pixel(&image, 16, 32), left);
        }
        Ok(())
    }

    #[test]
    fn a_frame_in_the_corner_of_a_larger_texture_looks_the_same() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = |effects: Vec<BackdropEffect>| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(0., 0., 64., 64., gpui::white()));
            scene.insert_primitive(quad(4., 8., 20., 12., gpui::red()));
            scene.insert_primitive(quad(50., 50., 14., 14., gpui::green()));
            for effect in effects {
                paint(&mut scene, effect, 64.);
            }
            scene.finish();
            scene
        };
        let middle = [16., 8., 40., 48.];
        let right = [32., 0., 32., 64.];
        for effects in [
            vec![],
            vec![test_effects::inversion(right, SIZE)],
            vec![test_effects::mirror(middle, SIZE)],
            vec![
                test_effects::mirror(middle, SIZE),
                test_effects::inversion(right, SIZE),
            ],
        ] {
            let scene = scene(effects);
            let exact = renderer.render_scene_to_image(&scene, size())?;
            let large = gpui::size(DevicePixels(256), DevicePixels(128));
            let target = renderer.core.create_render_target(large);
            let format = renderer.core.target_format;
            assert!(can_sample(&target.texture, format, large));
            assert!(!can_sample(&target.texture, format, size()));
            renderer.core.render_frame(
                &scene,
                &target.texture,
                &target.view,
                size(),
                wgpu::Color::BLACK,
                None,
            )?;
            if let Some(copy) = &renderer.core.effects.snapshot {
                assert_eq!(copy.size(), texture_extent(size()));
            }
            let pixels = renderer.core.read_render_target(&target)?;
            renderer.check_gpu_errors()?;
            let image = gpui::BgraImage::from_bgra(pixels.width, pixels.height, pixels.bytes)?;
            for y in 0..64 {
                for x in 0..64 {
                    assert_eq!(
                        image.pixels()[y * 256 + x],
                        pixel(&exact, x, y),
                        "at {x}, {y}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_damaged_corner_redraws_everything_that_the_effect_draws() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = |corner| {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(0., 0., 64., 64., gpui::white()));
            scene.insert_primitive(quad(8., 8., 4., 4., corner));
            paint(
                &mut scene,
                test_effects::mirror([8., 8., 48., 48.], SIZE),
                64.,
            );
            scene.finish();
            scene
        };
        renderer.render_scene(&scene(gpui::red()), size())?;
        let damage = Bounds {
            origin: gpui::point(DevicePixels(0), DevicePixels(0)),
            size: gpui::size(DevicePixels(12), DevicePixels(12)),
        };
        let blue = scene(gpui::blue());
        renderer.render_scene_damaged(&blue, size(), Some(damage))?;
        let damaged = renderer.read_image()?;
        assert_eq!(pixel(&damaged, 54, 10), BLUE);
        let full = renderer.render_scene_to_image(&blue, size())?;
        assert!(damaged == full);
        Ok(())
    }

    #[test]
    fn support_is_reported_as_effects_are_drawn() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        assert!(renderer.supports_backdrop_effects());
        assert!(
            !renderer
                .core
                .effects
                .supports(wgpu::TextureUsages::RENDER_ATTACHMENT),
            "a frame that can't be copied from"
        );
        // As on a GPU without compute shaders.
        renderer.core.effects.supported = false;
        assert!(!renderer.supports_backdrop_effects());
        let image = renderer.render_scene_to_image(&scene(gpui::red(), 64.), size())?;
        assert_eq!(pixel(&image, 12, 12), RED);
        Ok(())
    }

    fn inversion_chain(count: usize) -> BackdropEffect {
        let mut effect = test_effects::inversion([0., 0., 64., 64.], SIZE);
        let mut draw = effect.steps.pop().unwrap();
        for index in 0..count {
            effect.textures.push(EffectTexture {
                size: SIZE,
                format: EffectFormat::Rgba8Unorm,
                mip_levels: 1,
            });
            let mut offscreen = draw.clone();
            let EffectStep::Draw { target, area, .. } = &mut offscreen else {
                unreachable!()
            };
            *target = EffectTarget::Texture { index, mip: 0 };
            *area = None;
            effect.steps.push(offscreen);
            let EffectStep::Draw { bindings, .. } = &mut draw else {
                unreachable!()
            };
            bindings[1] = EffectBinding::Texture(index);
        }
        effect.steps.push(draw);
        effect
    }

    #[test]
    fn offscreen_reads_use_the_frame_and_do_not_retain_its_view() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut effect = inversion_chain(2);
        let last = effect.steps.clone();
        effect.steps.extend(last);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        paint(&mut scene, effect, 64.);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, size())?;
        assert!(image.pixels().iter().all(|pixel| *pixel == RED));
        assert!(renderer.core.effects.snapshot.is_none());
        let target = renderer.render_target.as_ref().unwrap();
        assert!(
            !renderer
                .core
                .effects
                .views
                .contains_key(&(target.texture.clone(), None))
        );
        for (_, resources) in renderer.core.effects.groups.keys() {
            assert!(!resources.iter().any(
                |resource| matches!(resource, Resource::Texture(view) if view == &target.view)
            ));
        }
        Ok(())
    }

    #[test]
    fn windows_on_one_device_compile_an_effect_once() -> anyhow::Result<()> {
        // Other tests use the same device, so they must not use this shader.
        static FILL: EffectShader = EffectShader {
            label: "fill",
            half_source: None,
            source: "
                @vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                    return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
                }
                @fragment fn green() -> @location(0) vec4f {
                    return vec4f(0., 1., 0., 1.);
                }
            ",
        };
        let mut scene = Scene::default();
        let bounds = quad(0., 0., 64., 64., gpui::red()).bounds;
        let fill = EffectStep::Draw {
            shader: FILL,
            vertex: "vertex",
            fragment: "green",
            bindings: Vec::new(),
            target: EffectTarget::Frame,
            blend: EffectBlend::Replace,
            vertices: 0..3,
            area: Some(bounds),
        };
        let effect = BackdropEffect {
            bounds,
            textures: Vec::new(),
            steps: vec![fill],
        };
        paint(&mut scene, effect, 64.);
        scene.finish();

        let mut first = WgpuHeadlessRenderer::new()?;
        let mut second =
            WgpuHeadlessRenderer::with_context(first.context.clone(), first.core.target_format);
        let compiled = |window: &WgpuHeadlessRenderer| {
            let pipelines = window.core.effects.pipelines.lock();
            let shader = FILL.source.as_ptr() as usize;
            pipelines.draws.keys().filter(|key| key.0 == shader).count()
        };
        assert_eq!((compiled(&first), compiled(&second)), (0, 0));
        let image = first.render_scene_to_image(&scene, size())?;
        assert_eq!(pixel(&image, 32, 32), GREEN);
        assert_eq!((compiled(&first), compiled(&second)), (1, 1));
        let image = second.render_scene_to_image(&scene, size())?;
        assert_eq!(pixel(&image, 32, 32), GREEN);
        assert_eq!((compiled(&first), compiled(&second)), (1, 1));
        Ok(())
    }

    /// Fills `area` with the color that the fragment shader returns, once per instance and half as wide.
    fn generated_fill(program: &Arc<EffectProgram>, instances: std::ops::Range<u32>) -> EffectStep {
        EffectStep::Program {
            program: program.clone(),
            vertex: "vertex",
            fragment: "fragment",
            bindings: vec![EffectBinding::Uniform(Rc::from([0., 1., 0., 1.]))],
            target: EffectTarget::Frame,
            blend: EffectBlend::Replace,
            vertices: 0..4,
            instances,
            area: Some(pixels(0., 0., 64., 64.)),
        }
    }

    fn generated(result: &str) -> Arc<EffectProgram> {
        Arc::new(EffectProgram {
            label: "generated".into(),
            source: format!(
                "
                @group(0) @binding(0) var<uniform> color: vec4f;
                @vertex fn vertex(
                    @builtin(vertex_index) index: u32,
                    @builtin(instance_index) instance: u32,
                ) -> @builtin(position) vec4f {{
                    let x = f32(index & 1u) + f32(instance) - 1.;
                    return vec4f(x, f32(index >> 1u) * 2. - 1., 0., 1.);
                }}
                @fragment fn fragment() -> @location(0) vec4f {{ return {result}; }}
                "
            ),
        })
    }

    fn effect_of(steps: Vec<EffectStep>) -> BackdropEffect {
        BackdropEffect {
            bounds: pixels(0., 0., 64., 64.),
            textures: Vec::new(),
            steps,
        }
    }

    fn scene_of(effect: BackdropEffect) -> Scene {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        paint(&mut scene, effect, 64.);
        scene.finish();
        scene
    }

    #[test]
    fn a_generated_shader_is_built_on_another_thread_and_draws_its_instances() -> anyhow::Result<()>
    {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut other = WgpuHeadlessRenderer::with_context(
            renderer.context.clone(),
            renderer.core.target_format,
        );
        let program = generated("color");
        let effect = |instances| effect_of(vec![generated_fill(&program, instances)]);

        let (state, build) = renderer.prepare_backdrop_effect(&effect(0..1));
        assert_eq!(state, EffectState::Building);
        let build = build.context("nothing to build")?;
        // Nobody else builds it, in this window or another one.
        for window in [&renderer, &other] {
            let (state, build) = window.prepare_backdrop_effect(&effect(0..1));
            assert_eq!(state, EffectState::Building);
            assert!(build.is_none());
        }
        std::thread::spawn(build)
            .join()
            .map_err(|_| anyhow::anyhow!("the build failed"))?;
        let shader = Arc::as_ptr(&program) as usize;
        let built = |window: &WgpuHeadlessRenderer| {
            let pipelines = window.core.effects.pipelines.lock();
            pipelines.draws.keys().filter(|key| key.0 == shader).count()
        };
        assert_eq!(built(&renderer), 1);
        for window in [&mut renderer, &mut other] {
            let (state, build) = window.prepare_backdrop_effect(&effect(0..2));
            assert_eq!(state, EffectState::Ready);
            assert!(build.is_none());
            let image = window.render_scene_to_image(&scene_of(effect(0..1)), size())?;
            assert_eq!([16, 48].map(|x| pixel(&image, x, 32)), [GREEN, RED]);
            let image = window.render_scene_to_image(&scene_of(effect(0..2)), size())?;
            assert_eq!([16, 48].map(|x| pixel(&image, x, 32)), [GREEN, GREEN]);
        }
        assert_eq!(built(&renderer), 1);
        Ok(())
    }

    #[test]
    fn a_generated_shader_that_is_not_valid_only_fails_its_effect() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let broken = effect_of(vec![generated_fill(&generated("missing"), 0..1)]);
        let (state, build) = renderer.prepare_backdrop_effect(&broken);
        assert_eq!(state, EffectState::Building);
        build.context("nothing to build")?();
        let (state, build) = renderer.prepare_backdrop_effect(&broken);
        let EffectState::Failed(reason) = state else {
            anyhow::bail!("a broken shader is {state:?}");
        };
        assert!(reason.starts_with("generated: "), "{reason}");
        assert!(build.is_none());

        // A step that no renderer accepts fails without a build.
        let mut without_area = generated_fill(&generated("color"), 0..1);
        if let EffectStep::Program { area, .. } = &mut without_area {
            *area = None;
        }
        let (state, build) = renderer.prepare_backdrop_effect(&effect_of(vec![without_area]));
        assert!(matches!(state, EffectState::Failed(_)), "{state:?}");
        assert!(build.is_none());

        let image = renderer.render_scene_to_image(&scene_of(broken), size())?;
        assert_eq!(pixel(&image, 16, 32), RED);
        Ok(())
    }

    #[test]
    fn a_device_that_other_threads_would_block_builds_nothing_for_them() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let is_gl = renderer.context.adapter.get_info().backend == wgpu::Backend::Gl;
        assert_eq!(renderer.core.effects.builds_in_background, !is_gl);
        renderer.core.effects.builds_in_background = false;
        let effect = effect_of(vec![generated_fill(&generated("color"), 0..1)]);
        let (state, build) = renderer.prepare_backdrop_effect(&effect);
        assert_eq!(state, EffectState::unsupported());
        assert!(build.is_none());
        Ok(())
    }

    #[test]
    fn an_effect_is_ready_when_the_shaders_of_its_images_are_built_too() -> anyhow::Result<()> {
        let renderer = WgpuHeadlessRenderer::new()?;
        let program = generated("color");
        let mut step = generated_fill(&program, 0..2);
        if let EffectStep::Program { target, area, .. } = &mut step {
            *target = EffectTarget::Image;
            *area = None;
        }
        let image = Rc::new(EffectImage {
            texture: EffectTexture {
                size: [4, 4],
                format: EffectFormat::Rgba16Float,
                mip_levels: 1,
            },
            contents: EffectContents::Steps {
                textures: Vec::new(),
                steps: vec![step],
            },
        });
        let effect = test_effects::image_over(image, [0., 0., 64., 64.], SIZE);
        // The draw over the frame is there already, so that only the image lacks something.
        let drawn = test_effects::image_over(test_effects::green_image(), [0., 0., 64., 64.], SIZE);
        if let (_, Some(build)) = renderer.prepare_backdrop_effect(&drawn) {
            build();
        }
        let (state, build) = renderer.prepare_backdrop_effect(&effect);
        assert_eq!(state, EffectState::Building);
        build.context("nothing to build")?();
        let (state, _) = renderer.prepare_backdrop_effect(&effect);
        assert_eq!(state, EffectState::Ready);
        Ok(())
    }

    #[test]
    fn what_a_generated_shader_built_goes_with_it() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let program = generated("color");
        let kept = generated("color.grba");
        for program in [&program, &kept] {
            let effect = effect_of(vec![generated_fill(program, 0..2)]);
            let (_, build) = renderer.prepare_backdrop_effect(&effect);
            build.context("nothing to build")?();
        }
        let shader = Arc::as_ptr(&program) as usize;
        let kept_shader = Arc::as_ptr(&kept) as usize;
        let cached = |renderer: &WgpuHeadlessRenderer, shader: usize| {
            let pipelines = renderer.core.effects.pipelines.lock();
            [
                pipelines.programs.contains_key(&shader),
                pipelines.modules.contains_key(&shader),
                pipelines.draws.keys().any(|key| key.0 == shader),
            ]
        };
        let mut empty = Scene::default();
        empty.finish();
        renderer.render_scene_to_image(&empty, size())?;
        assert_eq!(cached(&renderer, shader), [true; 3]);
        drop(program);
        renderer.render_scene_to_image(&empty, size())?;
        assert_eq!(cached(&renderer, shader), [false; 3]);
        assert_eq!(cached(&renderer, kept_shader), [true; 3]);
        Ok(())
    }

    #[test]
    fn only_effects_that_draw_what_they_read_use_the_copy() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        // It inverts the colors three times, first from the frame to a texture.
        paint(&mut scene, inversion_chain(2), 64.);
        paint(
            &mut scene,
            test_effects::inversion([0., 0., 32., 64.], SIZE),
            64.,
        );
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, size())?;
        assert_eq!(pixel(&image, 8, 32), RED);
        assert_eq!(pixel(&image, 48, 32), CYAN);

        let effects = &renderer.core.effects;
        let copy = effects.snapshot.clone().context("missing copy")?;
        let copy = &effects.views[&(copy, None)];
        let reads_copy = |(_, resources): &&GroupKey| {
            let is_copy =
                |resource: &Resource| matches!(resource, Resource::Texture(view) if view == copy);
            resources.iter().any(is_copy)
        };
        assert_eq!(effects.groups.keys().filter(reads_copy).count(), 1);
        Ok(())
    }

    #[test]
    fn offscreen_reads_fall_back_to_copy_only_targets() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let scene = rotation_scene(SIZE);
        let direct = renderer.render_scene_to_image(&scene, size())?;
        let target = renderer.render_target.as_ref().unwrap();
        let texture = renderer
            .core
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("copy_only_frame"),
                size: target.texture.size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: target.texture.format(),
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&Default::default());
        renderer.render_target = Some(OffscreenRenderTarget { texture, view });
        let copied = renderer.render_scene_to_image(&scene, size())?;
        assert!(renderer.core.effects.snapshot.is_some());
        assert_eq!(copied, direct);
        Ok(())
    }

    #[test]
    fn switching_between_compute_and_in_place_reads_releases_the_snapshot() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        for _ in 0..2 {
            let image = renderer.render_scene_to_image(&scene(gpui::red(), 48.), size())?;
            assert_eq!(pixel(&image, 12, 12), CYAN);
            assert!(renderer.core.effects.snapshot.is_some());
            let image = renderer.render_scene_to_image(&rotation_scene(SIZE), size())?;
            assert_eq!(pixel(&image, 12, 12), BLUE);
            assert!(renderer.core.effects.snapshot.is_none());
        }
        Ok(())
    }

    #[test]
    fn effect_chain_reuses_only_finished_targets() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        paint(&mut scene, inversion_chain(6), 64.);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, size())?;
        assert!(image.pixels().iter().all(|pixel| *pixel == CYAN));
        assert_eq!(renderer.core.effects.pool.len(), 2);
        Ok(())
    }

    #[test]
    fn later_mip_reads_keep_a_target_live() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let mut effect = inversion_chain(3);
        let EffectStep::Draw { bindings, .. } = &mut effect.steps[3] else {
            unreachable!()
        };
        bindings[1] = EffectBinding::TextureMip(0, 0);
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        paint(&mut scene, effect, 64.);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, size())?;
        assert!(image.pixels().iter().all(|pixel| *pixel == RED));
        assert_eq!(renderer.core.effects.pool.len(), 3);
        Ok(())
    }

    #[test]
    fn only_a_first_draw_that_clears_the_entire_texture_can_reuse_storage() {
        let mut effect = inversion_chain(5);
        let EffectStep::Draw { area, .. } = &mut effect.steps[2] else {
            unreachable!()
        };
        *area = Some(effect.bounds);
        effect.textures[3].mip_levels = 2;
        let mut compute = test_effects::channel_rotation([0., 0., 64., 64.], SIZE)
            .steps
            .remove(0);
        let EffectStep::Compute { target, .. } = &mut compute else {
            unreachable!()
        };
        *target = EffectTarget::Texture { index: 4, mip: 0 };
        effect.steps[4] = compute;
        let aliases = gpui::effect_texture_aliases(&effect.textures, &effect.steps);
        assert_eq!(aliases.as_slice(), &[None, None, None, None, None]);
    }

    fn rotation_scene(effect_size: [u32; 2]) -> Scene {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        paint(
            &mut scene,
            test_effects::channel_rotation([0., 0., 64., 64.], effect_size),
            64.,
        );
        scene.finish();
        scene
    }

    #[test]
    fn effect_pool_evicts_oldest_idle_textures_over_budget() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let bytes_32 = 32 * 32 * 4;
        let bytes_48 = 48 * 48 * 4;
        let bytes_64 = 64 * 64 * 4;
        let budget = bytes_48 + bytes_64;
        assert!(bytes_32 + bytes_48 <= budget);
        assert!(bytes_32 + bytes_48 + bytes_64 > budget);
        renderer.core.effects.pool.bytes_limit = budget;

        // Frames that draw everything keep nothing else.
        let everything = Some(Bounds::new(Default::default(), size()));
        renderer.render_scene_damaged(&rotation_scene([32, 32]), size(), everything)?;
        renderer.render_scene_damaged(&rotation_scene([48, 48]), size(), everything)?;
        assert_eq!(renderer.core.effects.pool.len(), 2);

        renderer.render_scene_damaged(&rotation_scene([64, 64]), size(), everything)?;
        let sizes: Vec<[u32; 2]> = renderer
            .core
            .effects
            .pool
            .iter()
            .map(|pooled| pooled.key.size)
            .collect();
        let pooled_bytes = renderer.core.effects.pool.bytes();
        assert!(pooled_bytes <= budget);
        assert_eq!(sizes.len(), 2);
        assert!(sizes.contains(&[48, 48]));
        assert!(sizes.contains(&[64, 64]));
        assert!(!sizes.contains(&[32, 32]));

        let len_before = renderer.core.effects.pool.len();
        renderer.render_scene_damaged(&rotation_scene([64, 64]), size(), everything)?;
        assert_eq!(renderer.core.effects.pool.len(), len_before);
        Ok(())
    }

    #[test]
    fn effect_pool_returns_to_budget_on_the_first_frame_without_effects() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        renderer.core.effects.pool.bytes_limit = 64 * 64 * 4;
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
        for x in [0., 32.] {
            paint(
                &mut scene,
                test_effects::channel_rotation([x, 0., 32., 64.], SIZE),
                64.,
            );
        }
        scene.finish();

        renderer.render_scene(&scene, size())?;
        assert_eq!(renderer.core.effects.pool.len(), 2);
        let everything = Some(Bounds::new(Default::default(), size()));
        renderer.render_scene_damaged(&Scene::default(), size(), everything)?;
        assert_eq!(renderer.core.effects.pool.len(), 1);
        let retained = renderer
            .core
            .effects
            .pool
            .iter()
            .next()
            .unwrap()
            .texture
            .clone();

        let image = renderer.render_scene_to_image(&scene, size())?;
        let pool = &renderer.core.effects.pool;
        assert!(pool.iter().any(|pooled| pooled.texture == retained));
        assert_eq!(pixel(&image, 16, 32), BLUE);
        assert_eq!(pixel(&image, 48, 32), BLUE);
        Ok(())
    }

    #[test]
    fn a_full_frame_keeps_only_the_textures_that_it_used() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let sizes = |renderer: &WgpuHeadlessRenderer| -> Vec<_> {
            let pool = renderer.core.effects.pool.iter();
            pool.map(|pooled| pooled.key.size).collect()
        };
        // An effect that grows has textures of another size in each frame.
        for side in [32, 40, 48] {
            let image = renderer.render_scene_to_image(&rotation_scene([side, side]), size())?;
            assert_eq!(pixel(&image, 32, 32), BLUE);
            assert_eq!(sizes(&renderer), [[side, side]]);
        }
        renderer.render_scene(&Scene::default(), size())?;
        assert!(sizes(&renderer).is_empty());
        assert!(renderer.core.effects.views.is_empty());
        Ok(())
    }

    #[test]
    fn effect_pool_keeps_latest_run_textures_even_above_budget() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        renderer.core.effects.pool.bytes_limit = 1;
        renderer.render_scene(&rotation_scene([64, 64]), size())?;
        assert_eq!(renderer.core.effects.pool.len(), 1);
        let pooled = renderer.core.effects.pool.iter().next().unwrap();
        assert_eq!(pooled.key.size, [64, 64]);
        assert!(!pooled.is_in_use());

        renderer.core.effects.release_temporaries();
        assert!(renderer.core.effects.pool.is_empty());
        assert!(renderer.core.effects.snapshot.is_none());
        Ok(())
    }

    #[test]
    fn rotating_over_budget_effects_do_not_thrash_the_pool() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let pairs = [(32, 48), (48, 64), (64, 32)];
        renderer.core.effects.pool.bytes_limit = (48 * 48 + 64 * 64) * 4;
        let everything = Some(Bounds::new(Default::default(), size()));
        let mut rounds = Vec::new();
        for _ in 0..4 {
            for (first, second) in pairs {
                let mut scene = Scene::default();
                scene.insert_primitive(quad(0., 0., 64., 64., gpui::red()));
                for side in [first, second] {
                    paint(
                        &mut scene,
                        test_effects::channel_rotation([0., 0., 64., 64.], [side, side]),
                        64.,
                    );
                }
                scene.finish();
                renderer.render_scene_damaged(&scene, size(), everything)?;
            }
            let mut textures: Vec<_> = renderer
                .core
                .effects
                .pool
                .iter()
                .map(|pooled| (pooled.key.size, pooled.texture.clone()))
                .collect();
            textures.sort_by_key(|(size, _)| *size);
            rounds.push(textures);
        }
        assert_eq!(rounds[3].len(), 3);
        assert!(rounds[2..].iter().all(|textures| *textures == rounds[2]));
        Ok(())
    }
}
