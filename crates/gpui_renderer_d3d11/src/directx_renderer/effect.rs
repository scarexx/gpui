//! Runs [`gpui::BackdropEffect`]s: copies the frame below each effect, then runs its compute and draw steps.

use std::{
    collections::HashMap,
    rc::{Rc, Weak},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context, Result};
use gpui::{
    Bounds, DamageRegion, EffectBinding, EffectBlend, EffectContents, EffectEntryPoints,
    EffectFormat, EffectImage, EffectShader, EffectStep, EffectTarget, EffectTexture, PaintCustom,
    PlacedEffect, ScaledPixels, Scene, effect_scissor,
};
use windows::Win32::{
    Foundation::RECT,
    Graphics::{
        Direct3D::{
            D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
            D3D11_SRV_DIMENSION_BUFFEREX, D3D11_SRV_DIMENSION_TEXTURE2D,
        },
        Direct3D11::*,
        Dxgi::Common::{
            DXGI_FORMAT, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS,
            DXGI_SAMPLE_DESC,
        },
    },
};

use super::effect_shaders::{Bytecode, COMPILER, CONSTANTS_SLOT, Program};
use super::update_buffer;

/// Temporary textures that the latest effects didn't use are dropped while all of them together take more than this.
const POOL_BYTES: u64 = 128 << 20;
/// How many frames a temporary texture or buffer survives without being used.
const IDLE_FRAMES: u64 = 2;
/// The first uniform slot that a shader can't use.
const MAX_UNIFORM_SLOT: u32 = CONSTANTS_SLOT;
const MAX_SAMPLERS: u32 = D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT;
const MAX_UNIFORM_BYTES: usize = 64 << 10;
const MAX_STORAGE_BYTES: usize = 128 << 20;

/// GPU objects for backdrop effects, reused across frames.
pub(super) struct Effects {
    /// Whether the device can run compute shaders that write textures.
    supported: bool,
    warned_unsupported: bool,
    /// Whether to wait for shaders. A window draws without them until they are compiled.
    pub(super) waits_for_shaders: bool,
    /// The last effects couldn't be drawn, so the app is told to do without.
    refused: bool,
    /// Exists while effects of the last frame that had any lack shaders, and is set once those are compiled.
    ready: Option<Arc<AtomicBool>>,
    /// Whether a shader that the current frame needs can't run.
    has_broken_shader: bool,
    /// The last frame lacks effects whose shaders weren't ready.
    incomplete: bool,
    on_ready: Option<Arc<dyn Fn() + Send + Sync>>,
    reported: Vec<String>,
    programs: HashMap<Program, Option<Shaders>>,
    fixed: Option<FixedState>,
    snapshot: Option<Rc<Texture>>,
    pool: Vec<PooledTexture>,
    pool_bytes_limit: u64,
    images: HashMap<*const EffectImage, CachedImage>,
    buffers: Vec<PooledBuffer>,
    frame: u64,
    run: u64,
}

#[derive(Clone)]
enum Shaders {
    Draw(ID3D11VertexShader, ID3D11PixelShader),
    Compute(ID3D11ComputeShader),
}

/// State objects that are the same for every effect.
#[derive(Clone)]
struct FixedState {
    sampler: Option<ID3D11SamplerState>,
    replace: ID3D11BlendState,
    source_over: ID3D11BlendState,
}

/// A texture and a view of it for everything that its format allows.
struct Texture {
    texture: ID3D11Texture2D,
    description: EffectTexture,
    whole: Option<ID3D11ShaderResourceView>,
    mips: Vec<MipViews>,
}

struct MipViews {
    source: Option<ID3D11ShaderResourceView>,
    storage: Option<ID3D11UnorderedAccessView>,
    target: Option<ID3D11RenderTargetView>,
}

struct PooledTexture {
    texture: Rc<Texture>,
    in_use: bool,
    last_frame: u64,
    last_run: u64,
}

struct CachedImage {
    owner: Weak<EffectImage>,
    texture: Rc<Texture>,
}

/// A buffer that gets new contents for every step that uses it.
struct PooledBuffer {
    kind: BufferKind,
    bytes: usize,
    buffer: ID3D11Buffer,
    view: Option<ID3D11ShaderResourceView>,
    in_use: bool,
    last_frame: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum BufferKind {
    Uniform,
    Storage,
}

/// The frame that effects read and draw to.
pub(super) struct Frame<'a> {
    pub(super) texture: &'a ID3D11Texture2D,
    pub(super) view: &'a Option<ID3D11RenderTargetView>,
    pub(super) size: [u32; 2],
    /// The part of the frame to redraw.
    pub(super) region: DamageRegion,
}

/// What a step's bindings can refer to.
struct Sources<'a> {
    textures: &'a [Rc<Texture>],
    snapshot: Option<&'a Rc<Texture>>,
    /// The image that the steps belong to.
    image: Option<&'a Rc<Texture>>,
}

enum Resource {
    Texture(Option<ID3D11ShaderResourceView>),
    Target(Option<ID3D11UnorderedAccessView>),
    Sampler(Option<ID3D11SamplerState>),
    Uniform(Option<ID3D11Buffer>),
    Storage(Option<ID3D11ShaderResourceView>),
}

/// Joins `region` with the bounds of every effect that it touches and that reads the frame.
///
/// Such an effect needs the pixels below it again, not the ones that it left there in the last frame, and may change
/// everything that it draws. One that doesn't read the frame draws each pixel on its own, so any part of it will do.
pub(super) fn cover_reads(
    scene: &Scene,
    mut region: DamageRegion,
    [width, height]: [u32; 2],
) -> DamageRegion {
    let reads: Vec<DamageRegion> = scene
        .customs
        .iter()
        .filter_map(PaintCustom::effect)
        .filter(|placed| placed.effect.steps.iter().any(EffectStep::reads_frame))
        .filter(|placed| drawn_area(placed, [width, height]).is_some())
        .filter_map(|placed| effect_scissor(placed.effect.bounds, None, width, height))
        .map(device_region)
        .collect();
    loop {
        let before = region;
        for read in &reads {
            if !region.intersect(*read).is_empty() {
                region = DamageRegion {
                    left: region.left.min(read.left),
                    top: region.top.min(read.top),
                    right: region.right.max(read.right),
                    bottom: region.bottom.max(read.bottom),
                };
            }
        }
        // A region that grew can reach what it missed before.
        if region == before {
            return region;
        }
    }
}

fn drawn_area(placed: &PlacedEffect, [width, height]: [u32; 2]) -> Option<DamageRegion> {
    effect_scissor(placed.effect.bounds, Some(&placed.clip), width, height).map(device_region)
}

/// Whether the effect may draw in `region`.
fn draws_in(placed: &PlacedEffect, size: [u32; 2], region: DamageRegion) -> bool {
    drawn_area(placed, size).is_some_and(|area| !area.intersect(region).is_empty())
}

fn device_region([x, y, width, height]: [u32; 4]) -> DamageRegion {
    DamageRegion {
        left: x as i32,
        top: y as i32,
        right: (x + width) as i32,
        bottom: (y + height) as i32,
    }
}

impl Effects {
    pub(super) fn new(device: &ID3D11Device, waits_for_shaders: bool) -> Self {
        Self {
            // SAFETY: the device is a live COM object.
            supported: unsafe { device.GetFeatureLevel() }.0 >= D3D_FEATURE_LEVEL_11_0.0,
            warned_unsupported: false,
            waits_for_shaders,
            refused: false,
            ready: None,
            has_broken_shader: false,
            incomplete: false,
            on_ready: None,
            reported: Vec::new(),
            programs: HashMap::new(),
            fixed: None,
            snapshot: None,
            pool: Vec::new(),
            pool_bytes_limit: POOL_BYTES,
            images: HashMap::new(),
            buffers: Vec::new(),
            frame: 0,
            run: 0,
        }
    }

    /// Lets go of everything that belongs to the device.
    pub(super) fn release(&mut self) {
        self.programs.clear();
        self.fixed = None;
        self.snapshot = None;
        self.pool.clear();
        self.images.clear();
        self.buffers.clear();
    }

    pub(super) fn release_scratch(&mut self) {
        self.snapshot = None;
        self.pool.clear();
        self.buffers.clear();
    }

    /// Starts over on a new device. Compiled shaders are kept, so nothing has to wait for them again.
    pub(super) fn recreate(&mut self, device: &ID3D11Device) {
        *self = Self {
            on_ready: self.on_ready.take(),
            pool_bytes_limit: self.pool_bytes_limit,
            ..Self::new(device, self.waits_for_shaders)
        };
    }

    pub(super) fn on_ready(&mut self, callback: Arc<dyn Fn() + Send + Sync>) {
        self.on_ready = Some(callback);
    }

    /// Whether effects are drawn. While shaders are compiled for the first ones, and if they can't be compiled, the
    /// app is told that they aren't, so that it draws something else.
    pub(super) fn supported(&self) -> bool {
        self.supported
            && (!self.refused
                || self
                    .ready
                    .as_ref()
                    .is_some_and(|ready| ready.load(Ordering::Acquire)))
    }

    /// Has a shader compiled that a later frame will need.
    pub(super) fn prepare_shader(&self, shader: &EffectShader, entry_points: EffectEntryPoints) {
        if self.supported {
            COMPILER.prepare(Program::new(shader, entry_points), shader);
        }
    }

    /// Whether the last frame lacks effects that can be drawn soon.
    pub(super) fn incomplete(&self) -> bool {
        self.incomplete
    }

    /// How many effects ran so far.
    #[cfg(test)]
    pub(super) fn runs(&self) -> u64 {
        self.run
    }

    fn report(&mut self, message: String) {
        if !self.reported.contains(&message) {
            log::error!("skipping a backdrop effect: {message}");
            self.reported.truncate(63);
            self.reported.push(message);
        }
    }

    /// Prepares the effects of `scene` that are in `region` and returns which of its customs to run. Returns whether
    /// the app should draw another scene instead, because it was told that effects work and none of them can run.
    pub(super) fn begin_frame(
        &mut self,
        device: &ID3D11Device,
        scene: &Scene,
        frame: &Frame<'_>,
    ) -> Result<(Vec<bool>, bool)> {
        let has_effects = scene.customs.iter().any(|custom| custom.effect().is_some());
        if !has_effects && self.frame == 0 {
            return Ok((Vec::new(), false));
        }
        self.release_unused(has_effects);
        self.incomplete = false;
        if !has_effects {
            return Ok((Vec::new(), false));
        }
        if !self.supported {
            if !std::mem::replace(&mut self.warned_unsupported, true) {
                log::warn!(
                    "the GPU has no compute shaders that write textures, so backdrop effects are not drawn"
                );
            }
            return Ok((Vec::new(), false));
        }

        let was_supported = self.supported();
        self.has_broken_shader = false;
        let (mut visible, mut drawable, mut reads_frame) = (false, false, false);
        let mut runs = Vec::with_capacity(scene.customs.len());
        for custom in &scene.customs {
            let Some(placed) = custom.effect() else {
                runs.push(false);
                continue;
            };
            if drawn_area(placed, frame.size).is_none() {
                runs.push(false);
                continue;
            }
            visible = true;
            let effect = &placed.effect;
            let ready = match self.prepare(device, &effect.textures, &effect.steps, None) {
                Ok(ready) => ready,
                Err(error) => {
                    self.report(format!("{error:#}"));
                    runs.push(false);
                    continue;
                }
            };
            drawable |= ready;
            self.incomplete |= !ready;
            let runs_now = ready && draws_in(placed, frame.size, frame.region);
            reads_frame |= runs_now && effect.steps.iter().any(EffectStep::reads_frame);
            runs.push(runs_now);
        }

        if !visible {
            return Ok((runs, false));
        }
        if !self.incomplete {
            self.ready = None;
        } else if self
            .ready
            .as_ref()
            .is_none_or(|ready| ready.load(Ordering::Acquire))
        {
            let ready = Arc::new(AtomicBool::new(false));
            self.ready = Some(ready.clone());
            let on_ready = self.on_ready.clone();
            COMPILER.when_ready(Box::new(move || {
                ready.store(true, Ordering::Release);
                if let Some(on_ready) = on_ready {
                    on_ready();
                }
            }));
        }
        self.refused = !drawable && (self.incomplete || self.has_broken_shader);
        let wants_another_scene = self.refused && was_supported && !self.waits_for_shaders;
        if reads_frame {
            self.ensure_snapshot(device, frame.texture)?;
        } else if !scene
            .customs
            .iter()
            .filter_map(PaintCustom::effect)
            .any(|placed| placed.effect.steps.iter().any(EffectStep::reads_frame))
        {
            self.snapshot = None;
        }
        Ok((runs, wants_another_scene))
    }

    fn release_unused(&mut self, has_effects: bool) {
        self.frame += 1;
        let frame = self.frame;
        self.pool
            .retain(|pooled| pooled.last_frame + IDLE_FRAMES >= frame);
        self.buffers
            .retain(|pooled| pooled.last_frame + IDLE_FRAMES >= frame);
        for pooled in &mut self.pool {
            // An effect that failed may not have returned its textures.
            pooled.in_use = false;
        }
        for pooled in &mut self.buffers {
            pooled.in_use = false;
        }
        self.images
            .retain(|_, image| image.owner.strong_count() > 0);
        if !has_effects {
            self.snapshot = None;
            self.trim(None);
        }
    }

    /// Drops the textures unused for longest, down to the budget, keeping those of the run `protected`.
    fn trim(&mut self, protected: Option<u64>) {
        let mut bytes: u64 = self
            .pool
            .iter()
            .map(|pooled| texture_bytes(pooled.texture.description))
            .sum();
        while bytes > self.pool_bytes_limit {
            let oldest = self
                .pool
                .iter()
                .enumerate()
                .filter(|(_, pooled)| !pooled.in_use && Some(pooled.last_run) != protected)
                .min_by_key(|(_, pooled)| pooled.last_run);
            let Some((index, _)) = oldest else {
                break;
            };
            bytes -= texture_bytes(self.pool.swap_remove(index).texture.description);
        }
    }

    /// Checks `steps` and creates the shaders that they need. Returns false while some are being compiled.
    fn prepare(
        &mut self,
        device: &ID3D11Device,
        textures: &[EffectTexture],
        steps: &[EffectStep],
        image: Option<EffectTexture>,
    ) -> Result<bool> {
        for texture in textures {
            check_texture(texture)?;
        }
        let mut ready = true;
        for step in steps {
            check_step(step, textures, image)?;
            let (shader, entry_points) = entry_points(step)?;
            ready &= self.shaders(device, shader, entry_points)?.is_some();
            for binding in step.bindings() {
                let EffectBinding::Image(image) = binding else {
                    continue;
                };
                if self.images.contains_key(&Rc::as_ptr(image)) {
                    continue;
                }
                check_texture(&image.texture)?;
                if let EffectContents::Steps { textures, steps } = &image.contents {
                    anyhow::ensure!(
                        steps.iter().all(|step| !step.reads_frame()
                            && !matches!(step.target(), EffectTarget::Frame | EffectTarget::Kept)),
                        "an effect image can't use the frame"
                    );
                    ready &= self.prepare(device, textures, steps, Some(image.texture))?;
                }
            }
        }
        Ok(ready)
    }

    /// Returns the shaders of a step, or `None` while they are being compiled.
    fn shaders(
        &mut self,
        device: &ID3D11Device,
        shader: &EffectShader,
        entry_points: EffectEntryPoints,
    ) -> Result<Option<Shaders>> {
        let program = Program::new(shader, entry_points);
        if let Some(shaders) = self.programs.get(&program) {
            return match shaders {
                Some(shaders) => Ok(Some(shaders.clone())),
                None => {
                    self.has_broken_shader = true;
                    anyhow::bail!("{}: {entry_points:?} can't run", shader.label)
                }
            };
        }
        let compiled = if self.waits_for_shaders {
            COMPILER.wait(program, shader)
        } else {
            match COMPILER.get(program, shader) {
                Some(compiled) => compiled,
                None => return Ok(None),
            }
        };
        let created = match compiled.as_ref() {
            Ok(bytecode) => create_shaders(device, bytecode)
                .with_context(|| format!("{}: {entry_points:?}", shader.label)),
            Err(error) => Err(anyhow::anyhow!("{error}")),
        };
        self.programs
            .insert(program, created.as_ref().ok().cloned());
        match created {
            Ok(shaders) => Ok(Some(shaders)),
            Err(error) => {
                self.has_broken_shader = true;
                // The effect fails with a shorter message from now on.
                self.reported
                    .push(format!("{}: {entry_points:?} can't run", shader.label));
                Err(error)
            }
        }
    }

    fn fixed(&mut self, device: &ID3D11Device) -> Result<FixedState> {
        if let Some(fixed) = &self.fixed {
            return Ok(fixed.clone());
        }
        let fixed = FixedState::new(device)?;
        self.fixed = Some(fixed.clone());
        Ok(fixed)
    }

    fn ensure_snapshot(&mut self, device: &ID3D11Device, frame: &ID3D11Texture2D) -> Result<()> {
        let mut description = D3D11_TEXTURE2D_DESC::default();
        // SAFETY: the texture is live and the description is written before the call returns.
        unsafe { frame.GetDesc(&mut description) };
        let size = [description.Width, description.Height];
        if self
            .snapshot
            .as_ref()
            .is_some_and(|snapshot| snapshot.description.size == size)
        {
            return Ok(());
        }
        self.snapshot = None;
        let description = EffectTexture {
            size,
            format: EffectFormat::Rgba8Unorm,
            mip_levels: 1,
        };
        let format = super::RENDER_TARGET_FORMAT;
        let usage = D3D11_BIND_SHADER_RESOURCE;
        self.snapshot = Some(Rc::new(Texture::new(
            device,
            description,
            format,
            usage,
            None,
        )?));
        Ok(())
    }

    /// Runs an effect that [`Self::begin_frame`] accepted, and logs why if it can't.
    ///
    /// Leaves its own state bound to `context`.
    pub(super) fn run(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        frame: &Frame<'_>,
        placed: &PlacedEffect,
    ) {
        self.run += 1;
        if let Err(error) = self.run_steps(device, context, frame, placed) {
            self.report(format!("{error:#}"));
        }
        for pooled in &mut self.pool {
            pooled.in_use = false;
        }
        self.trim(Some(self.run));
    }

    fn run_steps(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        frame: &Frame<'_>,
        placed: &PlacedEffect,
    ) -> Result<()> {
        let effect = &placed.effect;
        for step in &effect.steps {
            for binding in step.bindings() {
                if let EffectBinding::Image(image) = binding {
                    self.prepare_image(device, context, image)?;
                }
            }
        }
        let textures = self.allocate(device, &effect.textures)?;
        let snapshot = self.snapshot.clone();
        let sources = Sources {
            textures: &textures,
            snapshot: snapshot.as_ref(),
            image: None,
        };
        // The part of the frame that changed since it was last copied to the snapshot.
        let mut stale = Some(effect.bounds);
        for step in &effect.steps {
            if step.reads_frame()
                && let Some(area) = stale.take()
            {
                let snapshot = snapshot.as_ref().context("the frame isn't available")?;
                copy_area(context, frame, &snapshot.texture, area);
            }
            match step {
                EffectStep::Compute { .. } => self.compute(device, context, step, &sources)?,
                EffectStep::Draw {
                    target: EffectTarget::Frame,
                    area,
                    ..
                } => {
                    let area = area.context("a draw to the frame needs an area")?;
                    let [width, height] = frame.size;
                    let scissor = effect_scissor(area, Some(&placed.clip), width, height)
                        .map(|area| device_region(area).intersect(frame.region))
                        .filter(|area| !area.is_empty());
                    if let Some(scissor) = scissor {
                        self.draw(
                            device, context, step, &sources, frame.view, frame.size, scissor,
                        )?;
                        stale = Some(stale.map_or(area, |stale| stale.union(&area)));
                    }
                }
                EffectStep::Draw { .. } | EffectStep::Program { .. } => {
                    self.draw_offscreen(device, context, step, &sources)?;
                }
            }
        }
        Ok(())
    }

    fn allocate(
        &mut self,
        device: &ID3D11Device,
        descriptions: &[EffectTexture],
    ) -> Result<Vec<Rc<Texture>>> {
        descriptions
            .iter()
            .map(|description| {
                let free = self.pool.iter().position(|pooled| {
                    !pooled.in_use && pooled.texture.description == *description
                });
                let index = match free {
                    Some(index) => index,
                    None => {
                        self.pool.push(PooledTexture {
                            texture: Rc::new(Texture::for_effect(device, *description)?),
                            in_use: false,
                            last_frame: 0,
                            last_run: 0,
                        });
                        self.pool.len() - 1
                    }
                };
                let pooled = &mut self.pool[index];
                pooled.in_use = true;
                pooled.last_frame = self.frame;
                pooled.last_run = self.run;
                Ok(pooled.texture.clone())
            })
            .collect()
    }

    fn prepare_image(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        image: &Rc<EffectImage>,
    ) -> Result<()> {
        let key = Rc::as_ptr(image);
        if self.images.contains_key(&key) {
            return Ok(());
        }
        let description = image.texture;
        let texture = match &image.contents {
            EffectContents::Pixels(pixels) => {
                let [width, height] = description.size;
                let bytes_per_row = width * description.format.bytes_per_texel();
                anyhow::ensure!(
                    pixels.len() == bytes_per_row as usize * height as usize,
                    "an effect image has {} bytes, but its size is {width}x{height}",
                    pixels.len()
                );
                Rc::new(Texture::new(
                    device,
                    EffectTexture {
                        mip_levels: 1,
                        ..description
                    },
                    texture_format(description.format),
                    D3D11_BIND_SHADER_RESOURCE,
                    Some((pixels, bytes_per_row)),
                )?)
            }
            EffectContents::Kept => {
                let texture = Texture::for_effect(device, description)?;
                if let Some(target) = &texture.mip(0)?.target {
                    // SAFETY: the view belongs to this device.
                    unsafe { context.ClearRenderTargetView(target, &[0.0; 4]) };
                }
                Rc::new(texture)
            }
            EffectContents::Steps { textures, steps } => {
                for binding in steps.iter().flat_map(EffectStep::bindings) {
                    if let EffectBinding::Image(image) = binding {
                        self.prepare_image(device, context, image)?;
                    }
                }
                let texture = Rc::new(Texture::for_effect(device, description)?);
                let textures = self.allocate(device, textures)?;
                let sources = Sources {
                    textures: &textures,
                    snapshot: None,
                    image: Some(&texture),
                };
                for step in steps {
                    match step {
                        EffectStep::Compute { .. } => {
                            self.compute(device, context, step, &sources)?;
                        }
                        EffectStep::Draw { .. } | EffectStep::Program { .. } => {
                            self.draw_offscreen(device, context, step, &sources)?;
                        }
                    }
                }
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

    fn compute(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        step: &EffectStep,
        sources: &Sources<'_>,
    ) -> Result<()> {
        let EffectStep::Compute {
            shader,
            entry,
            workgroups: [x, y],
            ..
        } = step
        else {
            anyhow::bail!("not a compute step");
        };
        let Some(Shaders::Compute(shader)) =
            self.shaders(device, shader, EffectEntryPoints::Compute(entry))?
        else {
            anyhow::bail!("the shader isn't ready");
        };
        let resources = self.resolve_all(device, context, step, sources)?;
        let constants = self.constants(device, context, [*x, *y, 1])?;
        // SAFETY: everything belongs to this device, and the slices outlive the calls. A resource can't be bound for
        // writing and reading at once, so the last target is unbound first and this one afterwards.
        unsafe {
            context.OMSetRenderTargets(None, None);
            context.CSSetShader(&shader, None);
            context.CSSetConstantBuffers(CONSTANTS_SLOT, Some(&[constants]));
            for (slot, resource) in resources.iter().enumerate() {
                let slot = slot as u32;
                match resource {
                    Resource::Texture(view) | Resource::Storage(view) => {
                        context.CSSetShaderResources(slot, Some(std::slice::from_ref(view)));
                    }
                    Resource::Target(view) => {
                        context.CSSetUnorderedAccessViews(0, 1, Some(view), None);
                    }
                    Resource::Sampler(sampler) => {
                        context.CSSetSamplers(slot, Some(std::slice::from_ref(sampler)));
                    }
                    Resource::Uniform(buffer) => {
                        context.CSSetConstantBuffers(slot, Some(std::slice::from_ref(buffer)));
                    }
                }
            }
            context.Dispatch(*x, *y, 1);
            context.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            let unbound = vec![None; resources.len()];
            context.CSSetShaderResources(0, Some(&unbound));
        }
        self.return_buffers();
        Ok(())
    }

    fn draw_offscreen(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        step: &EffectStep,
        sources: &Sources<'_>,
    ) -> Result<()> {
        let EffectStep::Draw { target, area, .. } = step else {
            anyhow::bail!("not a draw");
        };
        let (texture, mip) = match *target {
            EffectTarget::Kept => {
                let image = step.kept_image().context("no kept image to draw to")?;
                let image = self.images.get(&Rc::as_ptr(image));
                (
                    image.context("no kept image to draw to")?.texture.clone(),
                    0,
                )
            }
            EffectTarget::Texture { index, mip } => {
                let texture = sources.textures.get(index);
                (texture.context("no such effect texture")?.clone(), mip)
            }
            EffectTarget::Image => (sources.image.context("no image to draw to")?.clone(), 0),
            EffectTarget::Frame => anyhow::bail!("not an offscreen draw"),
        };
        let size = texture.description.size.map(|side| (side >> mip).max(1));
        let view = &texture.mip(mip)?.target;
        let whole = match area {
            Some(area) => effect_scissor(*area, None, size[0], size[1]),
            None => {
                let view = view.as_ref().context("can't draw to this format")?;
                // SAFETY: the view belongs to this device.
                unsafe { context.ClearRenderTargetView(view, &[0.0; 4]) };
                Some([0, 0, size[0], size[1]])
            }
        };
        match whole {
            Some(scissor) => {
                let scissor = device_region(scissor);
                self.draw(device, context, step, sources, view, size, scissor)
            }
            None => Ok(()),
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        step: &EffectStep,
        sources: &Sources<'_>,
        target: &Option<ID3D11RenderTargetView>,
        [width, height]: [u32; 2],
        scissor: DamageRegion,
    ) -> Result<()> {
        let EffectStep::Draw {
            blend, vertices, ..
        } = step
        else {
            anyhow::bail!("not a draw");
        };
        let (shader, entry_points) = entry_points(step)?;
        let Some(Shaders::Draw(vertex, fragment)) = self.shaders(device, shader, entry_points)?
        else {
            anyhow::bail!("the shader isn't ready");
        };
        anyhow::ensure!(target.is_some(), "can't draw to this format");
        let fixed = self.fixed(device)?;
        let resources = self.resolve_all(device, context, step, sources)?;
        let constants = self.constants(device, context, [vertices.start, 0, 0])?;
        let blend = match blend {
            EffectBlend::Replace => &fixed.replace,
            EffectBlend::SourceOver => &fixed.source_over,
        };
        let viewport = D3D11_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let scissor = RECT {
            left: scissor.left,
            top: scissor.top,
            right: scissor.right,
            bottom: scissor.bottom,
        };
        // SAFETY: everything belongs to this device, and the slices outlive the calls.
        unsafe {
            // Without a depth buffer the depth test passes everywhere.
            context.OMSetRenderTargets(Some(std::slice::from_ref(target)), None);
            context.OMSetBlendState(blend, None, u32::MAX);
            context.OMSetDepthStencilState(None, 0);
            context.RSSetViewports(Some(&[viewport]));
            context.RSSetScissorRects(Some(&[scissor]));
            context.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            context.VSSetShader(&vertex, None);
            context.PSSetShader(&fragment, None);
            context.VSSetConstantBuffers(CONSTANTS_SLOT, Some(&[constants]));
            for (slot, resource) in resources.iter().enumerate() {
                let slot = slot as u32;
                match resource {
                    Resource::Texture(view) => {
                        context.PSSetShaderResources(slot, Some(std::slice::from_ref(view)));
                    }
                    Resource::Sampler(sampler) => {
                        context.PSSetSamplers(slot, Some(std::slice::from_ref(sampler)));
                    }
                    Resource::Uniform(buffer) => {
                        let buffer = Some(std::slice::from_ref(buffer));
                        context.VSSetConstantBuffers(slot, buffer);
                        context.PSSetConstantBuffers(slot, buffer);
                    }
                    Resource::Storage(view) => {
                        let view = Some(std::slice::from_ref(view));
                        context.VSSetShaderResources(slot, view);
                        context.PSSetShaderResources(slot, view);
                    }
                    Resource::Target(_) => {}
                }
            }
            context.Draw(vertices.len() as u32, vertices.start);
            let unbound = vec![None; resources.len()];
            context.VSSetShaderResources(0, Some(&unbound));
            context.PSSetShaderResources(0, Some(&unbound));
        }
        self.return_buffers();
        Ok(())
    }

    fn resolve_all(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        step: &EffectStep,
        sources: &Sources<'_>,
    ) -> Result<Vec<Resource>> {
        step.resources()
            .iter()
            .map(|binding| self.resolve(device, context, binding, step.target(), sources))
            .collect()
    }

    fn resolve(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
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
            EffectBinding::Frame => {
                let snapshot = sources.snapshot.context("the frame isn't available")?;
                Resource::Texture(snapshot.whole.clone())
            }
            EffectBinding::Texture(index) => Resource::Texture(texture(*index)?.whole.clone()),
            EffectBinding::TextureMip(index, mip) => {
                Resource::Texture(texture(*index)?.mip(*mip)?.source.clone())
            }
            EffectBinding::Image(image) => {
                let image = self.images.get(&Rc::as_ptr(image));
                let image = image.context("effect image wasn't prepared")?;
                Resource::Texture(image.texture.whole.clone())
            }
            EffectBinding::Target => {
                let mip = match target {
                    EffectTarget::Texture { index, mip } => texture(index)?.mip(mip)?,
                    EffectTarget::Image => sources.image.context("no image to write")?.mip(0)?,
                    EffectTarget::Frame | EffectTarget::Kept => {
                        anyhow::bail!("only a compute step's target is a storage texture")
                    }
                };
                anyhow::ensure!(mip.storage.is_some(), "a step can't write this format");
                Resource::Target(mip.storage.clone())
            }
            EffectBinding::LinearSampler => Resource::Sampler(self.fixed(device)?.sampler),
            EffectBinding::Uniform(values) => {
                let bytes = size_of_val(&**values).max(1).next_multiple_of(16);
                let buffer = self.buffer(device, context, BufferKind::Uniform, bytes, values)?;
                Resource::Uniform(Some(buffer.buffer.clone()))
            }
            EffectBinding::Storage(values) => {
                let bytes = size_of_val(&**values).max(4);
                let buffer = self.buffer(device, context, BufferKind::Storage, bytes, values)?;
                Resource::Storage(buffer.view.clone())
            }
        })
    }

    fn constants(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        [x, y, z]: [u32; 3],
    ) -> Result<Option<ID3D11Buffer>> {
        let values = [x, y, z, 0].map(f32::from_bits);
        let buffer = self.buffer(device, context, BufferKind::Uniform, 16, &values)?;
        Ok(Some(buffer.buffer.clone()))
    }

    /// Returns a buffer of `bytes` that starts with `values` and that no other binding of the step has. The driver
    /// keeps the contents apart that it had for earlier steps.
    fn buffer(
        &mut self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        kind: BufferKind,
        bytes: usize,
        values: &[f32],
    ) -> Result<&PooledBuffer> {
        let free = self
            .buffers
            .iter()
            .position(|pooled| !pooled.in_use && pooled.kind == kind && pooled.bytes == bytes);
        let index = match free {
            Some(index) => index,
            None => {
                self.buffers.push(PooledBuffer::new(device, kind, bytes)?);
                self.buffers.len() - 1
            }
        };
        let pooled = &mut self.buffers[index];
        pooled.in_use = true;
        pooled.last_frame = self.frame;
        if size_of_val(values) == bytes {
            update_buffer(context, &pooled.buffer, values)?;
        } else {
            let mut padded = values.to_vec();
            padded.resize(bytes / size_of::<f32>(), 0.0);
            update_buffer(context, &pooled.buffer, &padded)?;
        }
        Ok(pooled)
    }

    fn return_buffers(&mut self) {
        for pooled in &mut self.buffers {
            pooled.in_use = false;
        }
    }
}

impl PooledBuffer {
    fn new(device: &ID3D11Device, kind: BufferKind, bytes: usize) -> Result<Self> {
        let is_storage = kind == BufferKind::Storage;
        let description = D3D11_BUFFER_DESC {
            ByteWidth: bytes as u32,
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: if is_storage {
                D3D11_BIND_SHADER_RESOURCE.0 as u32
            } else {
                D3D11_BIND_CONSTANT_BUFFER.0 as u32
            },
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            MiscFlags: if is_storage {
                D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32
            } else {
                0
            },
            StructureByteStride: 0,
        };
        let mut buffer = None;
        // SAFETY: the description and the output slot outlive the call.
        unsafe { device.CreateBuffer(&description, None, Some(&mut buffer)) }
            .context("creating an effect buffer")?;
        let buffer = buffer.context("creating an effect buffer")?;
        let mut view = None;
        if is_storage {
            let description = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D11_SRV_DIMENSION_BUFFEREX,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    BufferEx: D3D11_BUFFEREX_SRV {
                        FirstElement: 0,
                        NumElements: (bytes / 4) as u32,
                        Flags: D3D11_BUFFEREX_SRV_FLAG_RAW.0 as u32,
                    },
                },
            };
            // SAFETY: the view covers exactly the buffer, and the output slot outlives the call.
            unsafe {
                device.CreateShaderResourceView(&buffer, Some(&description), Some(&mut view))
            }
            .context("creating a view of an effect buffer")?;
        }
        Ok(Self {
            kind,
            bytes,
            buffer,
            view,
            in_use: false,
            last_frame: 0,
        })
    }
}

impl Texture {
    fn for_effect(device: &ID3D11Device, description: EffectTexture) -> Result<Self> {
        let format = texture_format(description.format);
        let usage = texture_usage(description.format);
        Self::new(device, description, format, usage, None)
    }

    /// Creates a texture, filled with rows of a length in bytes if there are `pixels`.
    fn new(
        device: &ID3D11Device,
        description: EffectTexture,
        format: DXGI_FORMAT,
        usage: D3D11_BIND_FLAG,
        pixels: Option<(&[u8], u32)>,
    ) -> Result<Self> {
        let [width, height] = description.size;
        let pixels = pixels.map(|(pixels, bytes_per_row)| D3D11_SUBRESOURCE_DATA {
            pSysMem: pixels.as_ptr().cast(),
            SysMemPitch: bytes_per_row,
            SysMemSlicePitch: 0,
        });
        let texture_description = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: description.mip_levels,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: usage.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let pixels = pixels.as_ref().map(std::ptr::from_ref);
        let mut texture = None;
        // SAFETY: the caller checked that the pixels fill the only mip level, and everything outlives the call.
        unsafe { device.CreateTexture2D(&texture_description, pixels, Some(&mut texture)) }
            .with_context(|| format!("creating an effect texture of {width}x{height}"))?;
        let texture = texture.context("creating an effect texture")?;
        let source = |first_mip, mip_levels| -> Result<Option<ID3D11ShaderResourceView>> {
            let description = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_SRV {
                        MostDetailedMip: first_mip,
                        MipLevels: mip_levels,
                    },
                },
            };
            let mut view = None;
            // SAFETY: the texture has these mip levels, and the output slot outlives the call.
            unsafe {
                device.CreateShaderResourceView(&texture, Some(&description), Some(&mut view))
            }
            .context("creating a view of an effect texture")?;
            Ok(view)
        };
        let whole = source(0, description.mip_levels)?;
        let mips = (0..description.mip_levels)
            .map(|mip| {
                let mut views = MipViews {
                    source: match description.mip_levels {
                        1 => whole.clone(),
                        _ => source(mip, 1)?,
                    },
                    storage: None,
                    target: None,
                };
                if usage.contains(D3D11_BIND_UNORDERED_ACCESS) {
                    let description = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2D: D3D11_TEX2D_UAV { MipSlice: mip },
                        },
                    };
                    let (view, description) =
                        (Some(&raw mut views.storage), Some(&raw const description));
                    // SAFETY: as for the views above.
                    unsafe { device.CreateUnorderedAccessView(&texture, description, view) }
                        .context("creating a storage view of an effect texture")?;
                }
                if usage.contains(D3D11_BIND_RENDER_TARGET) {
                    let description = D3D11_RENDER_TARGET_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D11_RTV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D11_RENDER_TARGET_VIEW_DESC_0 {
                            Texture2D: D3D11_TEX2D_RTV { MipSlice: mip },
                        },
                    };
                    let (view, description) =
                        (Some(&raw mut views.target), Some(&raw const description));
                    // SAFETY: as for the views above.
                    unsafe { device.CreateRenderTargetView(&texture, description, view) }
                        .context("creating a target view of an effect texture")?;
                }
                Ok(views)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            texture,
            description,
            whole,
            mips,
        })
    }

    fn mip(&self, mip: u32) -> Result<&MipViews> {
        self.mips.get(mip as usize).context("no such mip level")
    }
}

impl FixedState {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let sampler_description = D3D11_SAMPLER_DESC {
            Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
            AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
            MipLODBias: 0.0,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D11_COMPARISON_ALWAYS,
            BorderColor: [0.0; 4],
            MinLOD: 0.0,
            MaxLOD: D3D11_FLOAT32_MAX,
        };
        let mut sampler = None;
        // SAFETY: the description and the output slot outlive the call.
        unsafe { device.CreateSamplerState(&sampler_description, Some(&mut sampler)) }
            .context("creating the effect sampler")?;
        let blend_state = |source_over: bool| -> Result<ID3D11BlendState> {
            let (enable, below) = match source_over {
                true => (true, D3D11_BLEND_INV_SRC_ALPHA),
                false => (false, D3D11_BLEND_ZERO),
            };
            let mut description = D3D11_BLEND_DESC::default();
            description.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                BlendEnable: enable.into(),
                SrcBlend: D3D11_BLEND_ONE,
                DestBlend: below,
                BlendOp: D3D11_BLEND_OP_ADD,
                SrcBlendAlpha: D3D11_BLEND_ONE,
                DestBlendAlpha: below,
                BlendOpAlpha: D3D11_BLEND_OP_ADD,
                RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
            };
            let mut state = None;
            // SAFETY: as for the sampler.
            unsafe { device.CreateBlendState(&description, Some(&mut state)) }
                .context("creating an effect blend state")?;
            state.context("creating an effect blend state")
        };
        Ok(Self {
            sampler,
            replace: blend_state(false)?,
            source_over: blend_state(true)?,
        })
    }
}

fn entry_points(step: &EffectStep) -> Result<(&EffectShader, EffectEntryPoints)> {
    Ok(match step {
        EffectStep::Compute { shader, entry, .. } => (shader, EffectEntryPoints::Compute(entry)),
        EffectStep::Draw {
            shader,
            vertex,
            fragment,
            ..
        } => (shader, EffectEntryPoints::Draw { vertex, fragment }),
        EffectStep::Program { .. } => {
            anyhow::bail!("this renderer doesn't draw generated shaders")
        }
    })
}

fn create_shaders(device: &ID3D11Device, bytecode: &Bytecode) -> Result<Shaders> {
    match bytecode.as_slice() {
        [vertex, fragment] => Ok(Shaders::Draw(
            super::create_vertex_shader(device, vertex)?,
            super::create_fragment_shader(device, fragment)?,
        )),
        [compute] => {
            let mut shader = None;
            // SAFETY: the bytecode and the output slot outlive the call.
            unsafe { device.CreateComputeShader(compute, None, Some(&mut shader)) }?;
            Ok(Shaders::Compute(
                shader.context("creating a compute shader")?,
            ))
        }
        _ => anyhow::bail!("unexpected bytecode"),
    }
}

/// Finds what is wrong with a step before anything is drawn.
fn check_step(
    step: &EffectStep,
    textures: &[EffectTexture],
    image: Option<EffectTexture>,
) -> Result<()> {
    let level = |index: usize, mip: u32| {
        let texture = textures.get(index).context("no such effect texture")?;
        anyhow::ensure!(mip < texture.mip_levels, "no such mip level");
        anyhow::Ok(texture.format)
    };
    for (slot, binding) in step.resources().iter().enumerate() {
        let slot = slot as u32;
        match binding {
            EffectBinding::Texture(index) => _ = level(*index, 0)?,
            EffectBinding::TextureMip(index, mip) => _ = level(*index, *mip)?,
            EffectBinding::LinearSampler => {
                anyhow::ensure!(slot < MAX_SAMPLERS, "a sampler can't be bound at {slot}");
            }
            EffectBinding::Uniform(values) => {
                anyhow::ensure!(
                    slot < MAX_UNIFORM_SLOT,
                    "an effect uniform can't be bound at {slot}"
                );
                anyhow::ensure!(
                    size_of_val(&**values) <= MAX_UNIFORM_BYTES,
                    "an effect uniform is too large"
                );
            }
            EffectBinding::Storage(values) => anyhow::ensure!(
                size_of_val(&**values) <= MAX_STORAGE_BYTES,
                "an effect storage buffer is too large"
            ),
            EffectBinding::Target => anyhow::ensure!(
                matches!(step, EffectStep::Compute { .. }),
                "only a compute step's target is a storage texture"
            ),
            EffectBinding::Frame | EffectBinding::Image(_) => {}
        }
    }
    let format = match step.target() {
        EffectTarget::Frame => None,
        EffectTarget::Texture { index, mip } => Some(level(index, mip)?),
        EffectTarget::Image => {
            let image = image.context("no image to write")?;
            anyhow::ensure!(
                image.mip_levels == 1,
                "steps can only write an effect image with one mip level"
            );
            Some(image.format)
        }
        EffectTarget::Kept => {
            let image = step.kept_image();
            let image = image.context("a kept draw's last binding is a kept image")?;
            anyhow::ensure!(
                image.texture.mip_levels == 1,
                "a kept image has one mip level"
            );
            Some(image.texture.format)
        }
    };
    let usage = match step {
        EffectStep::Compute { workgroups, .. } => {
            anyhow::ensure!(
                !matches!(step.target(), EffectTarget::Frame | EffectTarget::Kept),
                "a compute step can't write the frame or keep an image"
            );
            anyhow::ensure!(
                workgroups
                    .iter()
                    .all(|count| *count <= D3D11_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION),
                "an effect has too many workgroups"
            );
            D3D11_BIND_UNORDERED_ACCESS
        }
        EffectStep::Draw { area, .. } | EffectStep::Program { area, .. } => {
            anyhow::ensure!(
                area.is_some() || format.is_some(),
                "a draw to the frame needs an area"
            );
            D3D11_BIND_RENDER_TARGET
        }
    };
    if let Some(format) = format {
        anyhow::ensure!(
            texture_usage(format).contains(usage),
            "this step can't write a {format:?} effect texture"
        );
    }
    Ok(())
}

fn check_texture(texture: &EffectTexture) -> Result<()> {
    let [width, height] = texture.size;
    let sides = 1..=D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION;
    anyhow::ensure!(
        sides.contains(&width)
            && sides.contains(&height)
            && (1..=width.max(height).ilog2() + 1).contains(&texture.mip_levels),
        "invalid effect texture size {width}x{height} with {} mip levels",
        texture.mip_levels
    );
    Ok(())
}

fn copy_area(
    context: &ID3D11DeviceContext,
    frame: &Frame<'_>,
    snapshot: &ID3D11Texture2D,
    area: Bounds<ScaledPixels>,
) {
    let [width, height] = frame.size;
    let Some([x, y, width, height]) = effect_scissor(area, None, width, height) else {
        return;
    };
    let source = D3D11_BOX {
        left: x,
        top: y,
        front: 0,
        right: x + width,
        bottom: y + height,
        back: 1,
    };
    // SAFETY: the area lies within both textures, which have the same size and format.
    unsafe {
        context.CopySubresourceRegion(snapshot, 0, x, y, 0, frame.texture, 0, Some(&source));
    }
}

fn texture_usage(format: EffectFormat) -> D3D11_BIND_FLAG {
    match format {
        EffectFormat::Rgba8Unorm | EffectFormat::Rgba16Float => {
            D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_RENDER_TARGET
        }
        EffectFormat::R32Float => D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS,
        EffectFormat::R8Unorm => D3D11_BIND_SHADER_RESOURCE,
    }
}

fn texture_format(format: EffectFormat) -> DXGI_FORMAT {
    match format {
        EffectFormat::Rgba8Unorm => DXGI_FORMAT_R8G8B8A8_UNORM,
        EffectFormat::Rgba16Float => DXGI_FORMAT_R16G16B16A16_FLOAT,
        EffectFormat::R32Float => DXGI_FORMAT_R32_FLOAT,
        EffectFormat::R8Unorm => DXGI_FORMAT_R8_UNORM,
    }
}

fn texture_bytes(texture: EffectTexture) -> u64 {
    (0..texture.mip_levels)
        .map(|mip| {
            let [width, height] = texture.size.map(|side| u64::from((side >> mip).max(1)));
            width * height * u64::from(texture.format.bytes_per_texel())
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directx_devices::DirectXDevices;
    use crate::directx_renderer::{D3D11Renderer, tests::test_renderer};
    use gpui::{
        BackdropEffect, BgraImage, Damage, WindowBackgroundAppearance, point, size, test_effects,
    };

    const SIZE: [u32; 2] = [64, 64];
    const CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
    const BLACK: [u8; 4] = [0, 0, 0, 255];
    const RED: [u8; 4] = [0, 0, 255, 255];
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    const BLUE: [u8; 4] = [255, 0, 0, 255];
    const CYAN: [u8; 4] = [255, 255, 0, 255];
    const MAGENTA: [u8; 4] = [255, 0, 255, 255];

    fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        }
    }

    fn fill(scene: &mut Scene, bounds: Bounds<ScaledPixels>, color: gpui::Hsla) {
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: gpui::ContentMask { bounds },
            background: color.into(),
            ..Default::default()
        });
    }

    fn paint(scene: &mut Scene, effect: BackdropEffect, clip_width: f32) {
        let clip = gpui::ContentMask {
            bounds: bounds(0., 0., clip_width, 64.),
        };
        scene.insert_primitive(PaintCustom::backdrop_effect(Rc::new(effect), clip));
    }

    /// `effects` over a red frame.
    fn scene(effects: impl IntoIterator<Item = BackdropEffect>) -> Scene {
        let mut scene = Scene::default();
        fill(&mut scene, bounds(0., 0., 64., 64.), gpui::red());
        for effect in effects {
            paint(&mut scene, effect, 64.);
        }
        scene.finish();
        scene
    }

    /// Red below an effect with a clip, opaque green above it.
    fn order_scene() -> Scene {
        let mut scene = Scene::default();
        fill(&mut scene, bounds(0., 0., 64., 64.), gpui::red());
        paint(
            &mut scene,
            test_effects::inversion([8., 8., 48., 48.], SIZE),
            48.,
        );
        fill(
            &mut scene,
            bounds(24., 24., 16., 16.),
            gpui::rgb(0x00ff00).into(),
        );
        scene.finish();
        scene
    }

    fn render(renderer: &mut D3D11Renderer, scene: &Scene) -> Result<BgraImage> {
        renderer.render(scene, CLEAR)?;
        renderer.read_render_target(WindowBackgroundAppearance::Opaque)
    }

    fn pixel(image: &BgraImage, x: usize, y: usize) -> [u8; 4] {
        image.pixels()[y * 64 + x]
    }

    /// The same effect with shaders that nothing has compiled yet, which `change` may change.
    fn with_new_shaders(
        mut effect: BackdropEffect,
        change: impl Fn(&str) -> String,
    ) -> BackdropEffect {
        for step in &mut effect.steps {
            if let EffectStep::Compute { shader, .. } | EffectStep::Draw { shader, .. } = step {
                shader.source = Box::leak(change(shader.source).into());
            }
        }
        effect
    }

    /// Fills `area` with what `source` has at the same place, using `fragment`.
    fn draw_step(
        fragment: &str,
        [x, y, width, height]: [f32; 4],
        source: EffectBinding,
        target: EffectTarget,
    ) -> EffectStep {
        EffectStep::Draw {
            shader: EffectShader {
                label: "test_draw_step",
                source: Box::leak(
                    format!(
                        "@group(0) @binding(0) var source: texture_2d<f32>;
                        @group(0) @binding(1) var linear: sampler;
                        @vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {{
                            return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
                        }}
                        @fragment fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {{
                            {fragment}
                        }}"
                    )
                    .into(),
                ),
                half_source: None,
            },
            vertex: "vertex",
            fragment: "fragment",
            bindings: vec![source, EffectBinding::LinearSampler],
            target,
            blend: EffectBlend::Replace,
            vertices: 0..3,
            area: Some(bounds(x, y, width, height)),
        }
    }

    #[test]
    fn effects_keep_the_drawing_order_and_their_clip() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        let image = render(&mut renderer, &order_scene())?;
        assert_eq!(renderer.effects.runs(), 1);
        assert_eq!(pixel(&image, 2, 2), RED);
        assert_eq!(pixel(&image, 12, 12), CYAN);
        assert_eq!(pixel(&image, 32, 32), GREEN);
        assert_eq!(pixel(&image, 47, 12), CYAN);
        assert_eq!(pixel(&image, 48, 12), RED);
        assert!(renderer.supports_backdrop_effects());
        Ok(())
    }

    #[test]
    fn what_follows_an_effect_is_drawn_as_without_it() -> Result<()> {
        let paint_above = |scene: &mut Scene| {
            for x in [4., 36.] {
                let bounds = bounds(x, 4., 20., 20.);
                scene.insert_primitive(gpui::Quad {
                    bounds,
                    content_mask: gpui::ContentMask { bounds },
                    background: gpui::blue().into(),
                    corner_radii: gpui::Corners::all(ScaledPixels(6.)),
                    ..Default::default()
                });
                let mut builder = gpui::PathBuilder::fill();
                builder.move_to(point(gpui::px(x), gpui::px(36.)));
                builder.line_to(point(gpui::px(x + 20.), gpui::px(36.)));
                builder.line_to(point(gpui::px(x + 10.), gpui::px(60.)));
                builder.close();
                let mask = gpui::ContentMask {
                    bounds: Bounds {
                        origin: point(gpui::px(0.), gpui::px(0.)),
                        size: size(gpui::px(64.), gpui::px(64.)),
                    },
                };
                if let Ok(path) = builder.build() {
                    scene.insert_primitive(gpui::PaintedPath::new(
                        path,
                        1.0,
                        mask,
                        gpui::green().into(),
                    ));
                }
            }
            scene.finish();
        };
        let mut with_effect = Scene::default();
        fill(&mut with_effect, bounds(0., 0., 64., 64.), gpui::red());
        for area in [[0., 0., 64., 64.], [0., 0., 32., 64.]] {
            paint(&mut with_effect, test_effects::inversion(area, SIZE), 64.);
        }
        paint_above(&mut with_effect);
        let mut without = Scene::default();
        fill(&mut without, bounds(0., 0., 32., 64.), gpui::red());
        fill(
            &mut without,
            bounds(32., 0., 32., 64.),
            gpui::rgb(0x00ffff).into(),
        );
        paint_above(&mut without);

        let mut renderer = test_renderer(64, 64)?;
        let expected = render(&mut renderer, &without)?;
        assert!(render(&mut renderer, &with_effect)? == expected);
        assert_eq!(renderer.effects.runs(), 2);
        assert!(render(&mut renderer, &without)? == expected);
        Ok(())
    }

    #[test]
    fn effect_bindings_follow_steps_and_frames() -> Result<()> {
        let draw = |target, area, red, values: Vec<f32>| EffectStep::Draw {
            shader: EffectShader {
                label: "effect_bindings",
                half_source: None,
                source: "
                    @group(0) @binding(0) var<uniform> p: vec4f;
                    @group(0) @binding(1) var<storage, read> s: array<f32, 2>;
                    @vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                        let n = i - 2u;
                        return vec4f(f32(n & 1u) * 4. - 1., f32(n >> 1u) * 4. - 1., 0., 1.);
                    }
                    @fragment fn fragment() -> @location(0) vec4f {
                        return vec4f(p.x, s[1], p.z, 1.);
                    }
                ",
            },
            vertex: "vertex",
            fragment: "fragment",
            bindings: vec![
                EffectBinding::Uniform(Rc::from([red])),
                EffectBinding::Storage(values.into()),
            ],
            target,
            blend: EffectBlend::Replace,
            vertices: 2..5,
            area,
        };
        let band = |x| Some(bounds(x, 0., 16., 64.));
        let frame = EffectTarget::Frame;
        let mut renderer = test_renderer(64, 64)?;
        for red in [1., 0., 1.] {
            let effect = BackdropEffect {
                bounds: bounds(0., 0., 64., 64.),
                textures: Vec::new(),
                steps: vec![
                    draw(frame, band(0.), red, vec![0., 1. - red]),
                    draw(frame, band(16.), 0., vec![0., 1.]),
                    draw(frame, band(32.), 1., vec![1., 0., 1.]),
                    // Reading past the end gives zero.
                    draw(frame, band(48.), 0., vec![]),
                ],
            };
            let image = render(&mut renderer, &scene([effect]))?;
            assert_eq!(pixel(&image, 8, 32), if red == 1. { RED } else { GREEN });
            assert_eq!(pixel(&image, 24, 32), GREEN);
            assert_eq!(pixel(&image, 40, 32), RED);
            assert_eq!(pixel(&image, 56, 32), BLACK);
        }
        Ok(())
    }

    #[test]
    fn compute_steps_and_images_draw() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        let scene = scene([
            test_effects::channel_rotation([0., 0., 32., 64.], SIZE),
            test_effects::image_over(test_effects::green_image(), [32., 0., 32., 64.], SIZE),
        ]);
        for frame in 1..=3 {
            let image = render(&mut renderer, &scene)?;
            assert_eq!(pixel(&image, 16, 32), BLUE);
            assert_eq!(pixel(&image, 48, 32), GREEN);
            assert_eq!(renderer.effects.runs(), frame * 2);
        }
        Ok(())
    }

    #[test]
    fn steps_read_and_write_single_mip_levels() -> Result<()> {
        let level = |mip| EffectTarget::Texture { index: 0, mip };
        let effect = BackdropEffect {
            bounds: bounds(0., 0., 64., 64.),
            textures: vec![EffectTexture {
                size: SIZE,
                format: EffectFormat::Rgba16Float,
                mip_levels: 3,
            }],
            steps: vec![
                draw_step(
                    "return textureLoad(source, vec2i(at.xy), 0);",
                    [0., 0., 64., 64.],
                    EffectBinding::Frame,
                    level(0),
                ),
                EffectStep::Compute {
                    shader: EffectShader {
                        label: "test_half",
                        source: "
                            @group(0) @binding(0) var linear: sampler;
                            @group(0) @binding(1) var source: texture_2d<f32>;
                            @group(0) @binding(2) var half: texture_storage_2d<rgba16float, write>;
                            @compute @workgroup_size(8, 8)
                            fn shrink(@builtin(global_invocation_id) id: vec3u) {
                                let at = (vec2f(id.xy) + 0.5) / vec2f(textureDimensions(half));
                                textureStore(half, id.xy, textureSampleLevel(source, linear, at, 0.).gbra);
                            }
                        ",
                        half_source: None,
                    },
                    entry: "shrink",
                    bindings: vec![
                        EffectBinding::LinearSampler,
                        EffectBinding::TextureMip(0, 0),
                        EffectBinding::Target,
                    ],
                    target: level(1),
                    workgroups: [4, 4],
                },
                draw_step(
                    "return textureLoad(source, vec2i(at.xy) * 2, 0).gbra;",
                    [0., 0., 16., 16.],
                    EffectBinding::TextureMip(0, 1),
                    level(2),
                ),
                draw_step(
                    "return textureSampleLevel(source, linear, vec2f(0.5), floor(at.x / 16.));",
                    [0., 0., 48., 64.],
                    EffectBinding::Texture(0),
                    EffectTarget::Frame,
                ),
            ],
        };
        let mut renderer = test_renderer(64, 64)?;
        let image = render(&mut renderer, &scene([effect]))?;
        assert_eq!(pixel(&image, 8, 32), RED);
        assert_eq!(pixel(&image, 24, 32), BLUE);
        assert_eq!(pixel(&image, 40, 32), GREEN);
        assert_eq!(pixel(&image, 56, 32), RED);
        Ok(())
    }

    #[test]
    fn textures_are_written_in_the_formats_that_allow_it() -> Result<()> {
        for (format, drawable, writable) in [
            (EffectFormat::R8Unorm, false, false),
            (EffectFormat::R32Float, false, true),
            (EffectFormat::Rgba8Unorm, true, true),
            (EffectFormat::Rgba16Float, true, true),
        ] {
            let mut renderer = test_renderer(64, 64)?;
            let mut image = test_effects::green_image();
            Rc::get_mut(&mut image)
                .context("the image is shared")?
                .texture
                .format = format;
            let area = [0., 0., 64., 64.];
            let drawn = render(
                &mut renderer,
                &scene([test_effects::image_over(image, area, SIZE)]),
            )?;
            assert_eq!(
                pixel(&drawn, 32, 32),
                if drawable { GREEN } else { RED },
                "{format:?}"
            );

            let storage_format = match format {
                EffectFormat::R32Float => "r32float",
                EffectFormat::Rgba16Float => "rgba16float",
                EffectFormat::Rgba8Unorm | EffectFormat::R8Unorm => "rgba8unorm",
            };
            let source = format!(
                "@group(0) @binding(0) var written: texture_storage_2d<{storage_format}, write>;
                @compute @workgroup_size(8, 8)
                fn store(@builtin(global_invocation_id) id: vec3u) {{
                    textureStore(written, id.xy, vec4f(0.5, 0., 0., 1.));
                }}"
            );
            let effect = BackdropEffect {
                bounds: bounds(0., 0., 64., 64.),
                textures: vec![EffectTexture {
                    size: SIZE,
                    format,
                    mip_levels: 1,
                }],
                steps: vec![
                    EffectStep::Compute {
                        shader: EffectShader {
                            label: "test_write",
                            source: Box::leak(source.into()),
                            half_source: None,
                        },
                        entry: "store",
                        bindings: vec![EffectBinding::Target],
                        target: EffectTarget::Texture { index: 0, mip: 0 },
                        workgroups: [8, 8],
                    },
                    draw_step(
                        "return vec4f(0., 0., textureLoad(source, vec2i(at.xy), 0).r * 2., 1.);",
                        area,
                        EffectBinding::Texture(0),
                        EffectTarget::Frame,
                    ),
                ],
            };
            let image = render(&mut renderer, &scene([effect]))?;
            let [blue, _, red, _] = pixel(&image, 32, 32);
            assert_eq!((blue > 250, red == 0), (writable, writable), "{format:?}");
        }
        Ok(())
    }

    #[test]
    fn a_kept_image_holds_the_frame_of_the_effect_that_wrote_it() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        let kept = test_effects::kept_image(SIZE);
        for (color, inverted) in [(gpui::red(), CYAN), (gpui::blue(), [0, 255, 255, 255])] {
            let mut scene = Scene::default();
            fill(&mut scene, bounds(0., 0., 64., 64.), color);
            paint(&mut scene, test_effects::keep(kept.clone()), 64.);
            fill(
                &mut scene,
                bounds(0., 0., 64., 64.),
                gpui::rgb(0x00ff00).into(),
            );
            paint(
                &mut scene,
                test_effects::image_over(kept.clone(), [32., 0., 32., 64.], SIZE),
                64.,
            );
            scene.finish();
            let image = render(&mut renderer, &scene)?;
            assert_eq!(pixel(&image, 16, 32), GREEN);
            assert_eq!(pixel(&image, 48, 32), inverted);
        }
        Ok(())
    }

    #[test]
    fn a_damaged_corner_redraws_everything_that_the_effect_draws() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        let scene = |corner| {
            let mut scene = Scene::default();
            fill(&mut scene, bounds(0., 0., 64., 64.), gpui::white());
            fill(&mut scene, bounds(9., 9., 3., 3.), corner);
            paint(
                &mut scene,
                test_effects::mirror([8., 8., 48., 48.], SIZE),
                64.,
            );
            scene.finish();
            scene
        };
        renderer.render_region(&scene(gpui::red()), CLEAR, None)?;
        let blue = scene(gpui::blue());
        let mut damage = Damage::default();
        damage.bounds = DamageRegion {
            left: 0,
            top: 0,
            right: 13,
            bottom: 13,
        };
        renderer.render_region(&blue, CLEAR, Some(&damage))?;
        let damaged = renderer.read_render_target(WindowBackgroundAppearance::Opaque)?;
        assert_eq!(pixel(&damaged, 53, 10), BLUE);
        assert!(damaged == render(&mut renderer, &blue)?);
        assert_eq!(renderer.effects.runs(), 3);

        // Away from the effect it isn't run.
        damage.bounds = DamageRegion {
            left: 0,
            top: 58,
            right: 64,
            bottom: 64,
        };
        renderer.render_region(&blue, CLEAR, Some(&damage))?;
        assert_eq!(renderer.effects.runs(), 3);
        assert!(damaged == renderer.read_render_target(WindowBackgroundAppearance::Opaque)?);
        Ok(())
    }

    #[test]
    fn temporary_resources_are_released() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        renderer.effects.pool_bytes_limit = 64 * 64 * 4;
        let rotations = |effect_size| {
            scene([0., 32.].map(|x| test_effects::channel_rotation([x, 0., 32., 64.], effect_size)))
        };
        let two = rotations(SIZE);
        let green = scene([test_effects::image_over(
            test_effects::green_image(),
            [0., 0., 64., 64.],
            SIZE,
        )]);
        render(&mut renderer, &two)?;
        assert!(renderer.effects.snapshot.is_some());
        let within_budget = renderer.effects.pool.len();
        assert_eq!(within_budget, 1);

        render(&mut renderer, &green)?;
        assert!(renderer.effects.snapshot.is_none());
        assert_eq!(renderer.effects.images.len(), 1);
        drop(green);
        for _ in 0..=IDLE_FRAMES {
            render(&mut renderer, &Scene::default())?;
        }
        assert!(renderer.effects.pool.is_empty());
        assert!(renderer.effects.buffers.is_empty());
        assert!(renderer.effects.images.is_empty());
        Ok(())
    }

    #[test]
    fn a_shader_that_does_not_compile_only_costs_its_effect() -> Result<()> {
        let broken = || {
            with_new_shaders(
                test_effects::inversion([0., 0., 32., 64.], SIZE),
                |source| source.replace("textureLoad", "textureLode"),
            )
        };
        let mut renderer = test_renderer(64, 64)?;
        let both = scene([broken(), test_effects::inversion([32., 0., 32., 64.], SIZE)]);
        for _ in 0..2 {
            let image = render(&mut renderer, &both)?;
            assert_eq!(pixel(&image, 16, 32), RED);
            assert_eq!(pixel(&image, 48, 32), CYAN);
        }
        assert!(renderer.supports_backdrop_effects());
        let logged = renderer
            .effects
            .reported
            .iter()
            .filter(|message| message.contains("textureLode"));
        assert_eq!(logged.count(), 1);

        // With nothing else to show, the app has to draw something instead.
        let alone = scene([broken()]);
        renderer.effects.waits_for_shaders = false;
        while {
            render(&mut renderer, &alone)?;
            renderer.effects.incomplete()
        } {
            std::thread::yield_now();
        }
        assert!(!renderer.supports_backdrop_effects());
        let image = render(&mut renderer, &alone)?;
        assert!(!renderer.holds_frame());
        assert_eq!(pixel(&image, 16, 32), RED);
        Ok(())
    }

    #[test]
    fn a_device_without_compute_shaders_draws_the_rest() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        renderer.effects.supported = false;
        assert!(!renderer.supports_backdrop_effects());
        let image = render(&mut renderer, &order_scene())?;
        assert_eq!(pixel(&image, 12, 12), RED);
        assert_eq!(pixel(&image, 32, 32), GREEN);
        assert_eq!(renderer.effects.runs(), 0);
        Ok(())
    }

    #[test]
    fn a_frame_never_waits_for_shaders() -> Result<()> {
        let new = |area| with_new_shaders(test_effects::inversion(area, SIZE), str::to_owned);
        let mut renderer = test_renderer(64, 64)?;
        renderer.effects.waits_for_shaders = false;
        let (sender, ready) = std::sync::mpsc::channel();
        renderer.on_effects_ready(Arc::new(move || _ = sender.send(())));
        assert!(renderer.supports_backdrop_effects());

        // Nothing of the first effect can be drawn, so the app is asked for another scene.
        let left = scene([new([0., 0., 32., 64.])]);
        renderer.render(&left, CLEAR)?;
        assert!(renderer.holds_frame());
        assert_eq!(renderer.effects.runs(), 0);
        let fallback = scene([]);
        let image = render(&mut renderer, &fallback)?;
        assert!(!renderer.holds_frame());
        assert_eq!(pixel(&image, 16, 32), RED);
        ready.recv()?;
        assert!(renderer.supports_backdrop_effects());
        let image = render(&mut renderer, &left)?;
        assert!(!renderer.holds_frame());
        assert_eq!(pixel(&image, 16, 32), CYAN);
        assert_eq!(renderer.effects.runs(), 1);

        // One that comes later is left out until it is ready.
        let mut both = scene([]);
        for effect in [
            BackdropEffect {
                bounds: bounds(0., 0., 32., 64.),
                textures: Vec::new(),
                steps: left
                    .customs
                    .iter()
                    .filter_map(PaintCustom::effect)
                    .flat_map(|placed| placed.effect.steps.clone())
                    .collect(),
            },
            new([32., 0., 32., 64.]),
        ] {
            paint(&mut both, effect, 64.);
        }
        both.finish();
        let image = render(&mut renderer, &both)?;
        assert!(!renderer.holds_frame());
        assert!(renderer.supports_backdrop_effects());
        assert!(renderer.effects.incomplete());
        assert_eq!(pixel(&image, 16, 32), CYAN);
        assert_eq!(pixel(&image, 48, 32), RED);
        ready.recv()?;
        let image = render(&mut renderer, &both)?;
        assert!(!renderer.effects.incomplete());
        assert_eq!(pixel(&image, 48, 32), CYAN);
        Ok(())
    }

    #[test]
    fn a_lost_device_takes_no_effect_with_it() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        let kept = test_effects::kept_image(SIZE);
        let scene = scene([
            test_effects::keep(kept.clone()),
            test_effects::channel_rotation([0., 0., 16., 64.], SIZE),
            test_effects::image_over(test_effects::green_image(), [16., 0., 16., 64.], SIZE),
            test_effects::image_over(kept, [32., 0., 16., 64.], SIZE),
        ]);
        let check = |renderer: &mut D3D11Renderer| -> Result<()> {
            let image = render(renderer, &scene)?;
            for (x, expected) in [(8, BLUE), (24, GREEN), (40, CYAN), (56, RED)] {
                assert_eq!(pixel(&image, x, 32), expected);
            }
            Ok(())
        };
        check(&mut renderer)?;
        let ready = Arc::new(AtomicBool::new(false));
        renderer.on_effects_ready(Arc::new({
            let ready = ready.clone();
            move || ready.store(true, Ordering::Release)
        }));

        renderer.handle_device_lost(&DirectXDevices::new()?)?;
        assert!(renderer.effects.programs.is_empty() && renderer.effects.images.is_empty());
        assert!(renderer.effects.on_ready.is_some());
        // The compiled shaders outlive the device, so this frame doesn't have to wait.
        renderer.effects.waits_for_shaders = false;
        assert!(renderer.supports_backdrop_effects());
        check(&mut renderer)?;
        assert!(!renderer.effects.incomplete() && !ready.load(Ordering::Acquire));
        assert_eq!(renderer.effects.runs(), 4);
        Ok(())
    }

    #[test]
    fn subpixel_text_covers_a_frame_that_an_effect_cleared() -> Result<()> {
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
        let mut renderer = test_renderer(64, 64)?;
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
            .sprite_atlas()
            .get_or_insert_with(key.into(), &mut || {
                let size = size(gpui::DevicePixels(16), gpui::DevicePixels(16));
                Ok(Some((size, vec![255; 16 * 16 * 4].into())))
            })?
            .context("no glyph tile")?;
        let area = bounds(0., 0., 64., 64.);
        let draw = |fragment, bindings| BackdropEffect {
            bounds: area,
            textures: Vec::new(),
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
            fill(&mut scene, area, gpui::white());
            if is_cleared {
                paint(&mut scene, draw("clear", Vec::new()), 64.);
            }
            for (x, color) in [(16., gpui::black()), (32., gpui::black().opacity(0.5))] {
                let bounds = bounds(x, 16., 16., 16.);
                scene.insert_primitive(gpui::SubpixelSprite {
                    order: 0,
                    pad: 0,
                    bounds,
                    content_mask: gpui::ContentMask { bounds },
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
            let image = render(&mut renderer, &scene)?;
            assert_eq!(pixel(&image, 8, 24), [255; 4], "{is_cleared}");
            assert_eq!(pixel(&image, 24, 24), BLACK, "{is_cleared}");
            let [blue, green, red, alpha] = pixel(&image, 40, 24);
            assert_eq!(alpha, 255, "{is_cleared}");
            for channel in [blue, green, red] {
                assert!((126..=129).contains(&channel), "{is_cleared}: {channel}");
            }
        }
        Ok(())
    }

    #[test]
    fn overlapping_effects_see_each_other() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        let scene = scene([
            test_effects::inversion([0., 0., 64., 64.], SIZE),
            test_effects::channel_rotation([0., 0., 32., 64.], SIZE),
        ]);
        let image = render(&mut renderer, &scene)?;
        assert_eq!(pixel(&image, 48, 32), CYAN);
        // Red gets the green, green the blue and blue the red of cyan.
        assert_eq!(pixel(&image, 16, 32), [0, 255, 255, 255]);
        assert_ne!(pixel(&image, 16, 32), MAGENTA);
        Ok(())
    }

    #[test]
    fn release_buffers_drops_effect_scratch_and_keeps_programs() -> Result<()> {
        let mut renderer = test_renderer(64, 64)?;
        let scene = scene([test_effects::inversion([0., 0., 64., 64.], SIZE)]);
        let before = render(&mut renderer, &scene)?;
        assert!(renderer.effects.snapshot.is_some());
        assert!(!renderer.effects.programs.is_empty());

        renderer.release_buffers();
        assert!(renderer.effects.snapshot.is_none());
        assert!(renderer.effects.pool.is_empty());
        assert!(renderer.effects.buffers.is_empty());
        assert!(!renderer.effects.programs.is_empty());

        renderer.ensure_resources()?;
        let after = render(&mut renderer, &scene)?;
        assert!(after == before);
        assert!(renderer.effects.snapshot.is_some());
        Ok(())
    }
}
