use super::*;
use gpui::{AtlasTile, CustomPass, PaintCustom, effect_groups};
use objc2_metal::{MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerState, MTLScissorRect};
use std::{
    collections::{BTreeMap, HashMap},
    rc::Rc,
};

type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type Sampler = Retained<ProtocolObject<dyn MTLSamplerState>>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Source = &'static str;

#[derive(Default)]
pub(super) struct Cache {
    libraries: HashMap<Source, Retained<ProtocolObject<dyn MTLLibrary>>>,
    pipelines: BTreeMap<(Source, Source, Source), Pipeline>,
    sampler: Option<Sampler>,
    blur: [Option<BlurPipelines>; 2],
    pub(super) blur_targets: Vec<BlurTarget>,
    frame: u64,
}

pub(super) struct BlurTarget {
    pub(super) texture: Texture,
    used: u64,
    busy: bool,
}

struct BlurPipelines {
    reduce: Pipeline,
    gauss: Pipeline,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BackdropBlur {
    pub sigma: f32,
    pub linear: bool,
}

struct Backdrop {
    blur: BackdropBlur,
    bounds: Bounds<ScaledPixels>,
    content_mask: ContentMask<ScaledPixels>,
}

const BLUR_REACH: f32 = 3.;
const REDUCED_SIGMA: f32 = 4.;
const BLUR_IDLE_FRAMES: u64 = 2;

struct Draw {
    backdrop: Option<Backdrop>,
    pipeline: Pipeline,
    uniforms: Box<[f32]>,
    vertices: Box<[f32]>,
    count: usize,
    inputs: [Option<Texture>; 2],
    sampler: Sampler,
}

impl MetalRenderer {
    /// Creates a texture for [`Self::encode_offscreen`].
    pub fn new_scene_texture(&self, size: Size<DevicePixels>) -> Result<Texture> {
        gpui::validate_render_target_size(size, crate::metal_atlas::MAX_TEXTURE_SIZE.width)?;
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: The dimensions are positive and this descriptor creates a 2D texture.
        unsafe {
            descriptor.setWidth(size.width.0 as usize);
            descriptor.setHeight(size.height.0 as usize);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Private);
        self.device
            .newTextureWithDescriptor(&descriptor)
            .context("allocating scene texture")
    }

    /// Draws a scene over all of `texture`, for a later frame to sample.
    ///
    /// The passes share one command buffer with the next frame, because every
    /// command buffer in flight holds almost 2 MB of driver memory.
    pub fn encode_offscreen(&mut self, scene: &Scene, texture: &Texture) -> Result<()> {
        let width = i32::try_from(texture.width()).context("offscreen target width overflow")?;
        let height = i32::try_from(texture.height()).context("offscreen target height overflow")?;
        let extent = size(DevicePixels(width), DevicePixels(height));
        gpui::validate_render_target_size(extent, crate::metal_atlas::MAX_TEXTURE_SIZE.width)?;
        anyhow::ensure!(
            texture.usage().contains(MTLTextureUsage::RenderTarget),
            "offscreen target cannot be rendered to"
        );
        anyhow::ensure!(
            texture.pixelFormat() == MTLPixelFormat::BGRA8Unorm,
            "offscreen target must use BGRA8Unorm"
        );
        objc2::rc::autoreleasepool(|_| {
            let command_buffer = self.offscreen_command_buffer()?;
            self.encode_scene(scene, texture, extent, &command_buffer)
        })
    }

    fn offscreen_command_buffer(
        &mut self,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        if self.offscreen.is_none() {
            self.offscreen = self.command_queue.commandBuffer();
        }
        self.offscreen
            .clone()
            .context("creating offscreen command buffer")
    }

    pub fn for_device(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        Self::new_internal(device.retain(), None, false, Default::default())
    }

    pub fn paint_custom(
        &mut self,
        scene: &mut Scene,
        pass: CustomPass<'_>,
        input: Option<&ProtocolObject<dyn MTLTexture>>,
    ) -> Result<()> {
        self.paint_inputs(scene, pass, [input.map(Message::retain), None])
    }

    pub fn paint_tiles(
        &mut self,
        scene: &mut Scene,
        pass: CustomPass<'_>,
        tiles: [&AtlasTile; 2],
    ) -> Result<()> {
        let inputs = tiles.map(|tile| self.sprite_atlas.metal_texture_to_keep(tile.texture_id));
        self.paint_inputs(scene, pass, inputs)
    }

    pub fn paint_inputs(
        &mut self,
        scene: &mut Scene,
        pass: CustomPass<'_>,
        inputs: [Option<Texture>; 2],
    ) -> Result<()> {
        self.paint_pass(scene, pass, inputs, None)
    }

    pub fn paint_backdrop(
        &mut self,
        scene: &mut Scene,
        pass: CustomPass<'_>,
        blur: BackdropBlur,
        input: Option<Texture>,
    ) -> Result<()> {
        validate_blur_sigma(blur.sigma)?;
        self.paint_pass(scene, pass, [None, input], Some(blur))
    }

    fn linear_sampler(&mut self) -> Result<Sampler> {
        if self.custom.sampler.is_none() {
            let desc = MTLSamplerDescriptor::new();
            desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
            desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
            self.custom.sampler = self.device.newSamplerStateWithDescriptor(&desc);
        }
        self.custom
            .sampler
            .clone()
            .context("creating custom sampler")
    }

    fn paint_pass(
        &mut self,
        scene: &mut Scene,
        pass: CustomPass<'_>,
        inputs: [Option<Texture>; 2],
        blur: Option<BackdropBlur>,
    ) -> Result<()> {
        anyhow::ensure!(
            (1..1024).contains(&pass.uniforms.len()) && pass.vertices.len() < 1024,
            "invalid inline data"
        );
        anyhow::ensure!(
            bounds_are_finite(pass.bounds),
            "custom pass bounds must be finite"
        );
        anyhow::ensure!(
            inputs
                .iter()
                .flatten()
                .all(|texture| texture.usage().contains(MTLTextureUsage::ShaderRead)),
            "custom pass input texture cannot be sampled"
        );
        let cache = &mut self.custom;
        // Compare the short entry point names first instead of hashing the entire shader on every draw.
        let key = (pass.vertex, pass.fragment, pass.source);
        let pipeline = match cache.pipelines.get(&key) {
            Some(pipeline) => pipeline.clone(),
            None => {
                if !cache.libraries.contains_key(pass.source) {
                    let library = self
                        .device
                        .newLibraryWithSource_options_error(&NSString::from_str(pass.source), None)
                        .context("compiling custom shader")?;
                    cache.libraries.insert(pass.source, library);
                }
                let pipeline = pipeline_with_blend(
                    &self.device,
                    &cache.libraries[pass.source],
                    pass.fragment,
                    pass.vertex,
                    pass.fragment,
                    MTLPixelFormat::BGRA8Unorm,
                    Some(MTLBlendFactor::One),
                )?;
                cache.pipelines.insert(key, pipeline.clone());
                pipeline
            }
        };
        let sampler = self.linear_sampler()?;
        let mut bounds = pass.bounds;
        let mut content_mask = pass.content_mask;
        let backdrop = blur.map(|blur| {
            let backdrop = Backdrop {
                blur,
                bounds,
                content_mask,
            };
            let reach = ScaledPixels(blur.sigma * BLUR_REACH);
            bounds = bounds.intersect(&content_mask.bounds);
            if !bounds.is_empty() {
                bounds = bounds.dilate(reach);
            }
            content_mask.bounds = bounds;
            backdrop
        });
        let data = Rc::new(Draw {
            backdrop,
            pipeline,
            uniforms: pass.uniforms.into(),
            vertices: pass.vertices.into(),
            count: pass.vertex_count as usize,
            inputs,
            sampler,
        });
        scene.insert_primitive(PaintCustom {
            order: 0,
            bounds,
            content_mask,
            reads_target: blur.is_some(),
            data,
        });
        Ok(())
    }
}

/// Splits a run of backdrop blurs into groups in which none samples what an earlier one draws. Other
/// runs stay whole.
pub(super) fn groups(run: &[PaintCustom]) -> impl Iterator<Item = &[PaintCustom]> {
    let blurs = run
        .first()
        .is_some_and(|custom| custom.reads_target && custom.effect().is_none());
    let (whole, split) = if blurs {
        (None, run)
    } else {
        (Some(run), &run[..0])
    };
    whole.into_iter().chain(effect_groups(split, samples))
}

/// Whether the backdrop blur `item` samples pixels which the backdrop blur `other` draws.
fn samples(item: &PaintCustom, other: &PaintCustom) -> bool {
    let drawn = other
        .data
        .downcast_ref::<Draw>()
        .and_then(|draw| draw.backdrop.as_ref())
        .map(|backdrop| backdrop.bounds.intersect(&backdrop.content_mask.bounds));
    drawn.is_some_and(|drawn| item.bounds.intersects(&drawn))
}

fn validate_blur_sigma(sigma: f32) -> Result<()> {
    anyhow::ensure!(
        sigma.is_finite() && (0.0..=512.).contains(&sigma),
        "invalid blur"
    );
    Ok(())
}

fn blur_downsample_factor(sigma: f32) -> f32 {
    let mut factor = 1.;
    while factor < 16. && sigma / (factor * 2.) >= REDUCED_SIGMA {
        factor *= 2.;
    }
    factor
}

fn bounds_are_finite(bounds: Bounds<ScaledPixels>) -> bool {
    bounds.origin.x.0.is_finite()
        && bounds.origin.y.0.is_finite()
        && bounds.size.width.0.is_finite()
        && bounds.size.height.0.is_finite()
}

fn bounds_has_nan(bounds: Bounds<ScaledPixels>) -> bool {
    bounds.origin.x.0.is_nan()
        || bounds.origin.y.0.is_nan()
        || bounds.size.width.0.is_nan()
        || bounds.size.height.0.is_nan()
}

fn scissor(
    bounds: Bounds<ScaledPixels>,
    content_mask: &ContentMask<ScaledPixels>,
    width: u32,
    height: u32,
) -> Option<[u32; 4]> {
    if bounds_has_nan(bounds) || bounds_has_nan(content_mask.bounds) {
        return None;
    }
    let clip = bounds.intersect(&content_mask.bounds);
    let x = clip.origin.x.0.round() as u32;
    let y = clip.origin.y.0.round() as u32;
    let right = (clip.right().0.round() as u32).min(width);
    let bottom = (clip.bottom().0.round() as u32).min(height);
    (x < right && y < bottom).then(|| [x, y, right - x, bottom - y])
}

fn fullscreen_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    vertex: &str,
    fragment: &str,
    format: MTLPixelFormat,
) -> Result<Pipeline> {
    let function = |name: &str| {
        library
            .newFunctionWithName(&NSString::from_str(name))
            .with_context(|| format!("locating function {name}"))
    };
    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(fragment)));
    descriptor.setVertexFunction(Some(function(vertex)?.as_ref()));
    descriptor.setFragmentFunction(Some(function(fragment)?.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color.setPixelFormat(format);
    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {fragment} pipeline"))
}

pub(super) struct Blurred {
    texture: Texture,
    area: [f32; 4],
}

impl MetalRenderer {
    /// Drops the blur targets that recent frames left unused, also when no
    /// backdrop follows them.
    pub(super) fn begin_blur_frame(&mut self) {
        let cache = &mut self.custom;
        cache.frame += 1;
        let frame = cache.frame;
        cache
            .blur_targets
            .retain(|target| frame - target.used <= BLUR_IDLE_FRAMES);
    }

    pub(super) fn end_backdrops(&mut self) {
        for target in &mut self.custom.blur_targets {
            target.busy = false;
        }
    }

    pub(super) fn encode_backdrop(
        &mut self,
        item: &PaintCustom,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<Option<Blurred>> {
        let Some(backdrop) = item
            .data
            .downcast_ref::<Draw>()
            .and_then(|draw| draw.backdrop.as_ref())
        else {
            return Ok(None);
        };
        let (width, height) = (target.width() as u32, target.height() as u32);
        let Some([x, y, w, h]) = scissor(backdrop.bounds, &backdrop.content_mask, width, height)
        else {
            return Ok(None);
        };
        if target.isFramebufferOnly() || !target.usage().contains(MTLTextureUsage::ShaderRead) {
            return Ok(None);
        }
        let reach = (backdrop.blur.sigma * BLUR_REACH).ceil() as u32;
        let left = x.saturating_sub(reach);
        let top = y.saturating_sub(reach);
        let area = [
            left as f32,
            top as f32,
            ((x + w + reach).min(width) - left) as f32,
            ((y + h + reach).min(height) - top) as f32,
        ];
        let texture = self.encode_blur(command_buffer, target, area, backdrop.blur, false)?;
        Ok(Some(Blurred { texture, area }))
    }

    /// Blurs all of `source`, a texture from [`Self::new_scene_texture`], before
    /// the next frame, in its command buffer. Returns `source` itself if the
    /// blur is too small to work on a reduced copy.
    pub fn blur(&mut self, source: &Texture, sigma: f32) -> Result<Texture> {
        validate_blur_sigma(sigma)?;
        let width = i32::try_from(source.width()).context("blur source width overflow")?;
        let height = i32::try_from(source.height()).context("blur source height overflow")?;
        gpui::validate_render_target_size(
            size(DevicePixels(width), DevicePixels(height)),
            crate::metal_atlas::MAX_TEXTURE_SIZE.width,
        )?;
        anyhow::ensure!(
            source.usage().contains(MTLTextureUsage::ShaderRead),
            "blur source cannot be sampled"
        );
        if sigma == 0. {
            return Ok(source.retain());
        }
        let in_place = blur_downsample_factor(sigma) == 1.;
        if in_place {
            anyhow::ensure!(
                source.usage().contains(MTLTextureUsage::RenderTarget),
                "in-place blur source cannot be rendered to"
            );
            anyhow::ensure!(
                source.pixelFormat() == MTLPixelFormat::BGRA8Unorm,
                "in-place blur source must use BGRA8Unorm"
            );
        }
        objc2::rc::autoreleasepool(|_| {
            let command_buffer = self.offscreen_command_buffer()?;
            let area = [0., 0., source.width() as f32, source.height() as f32];
            let blur = BackdropBlur {
                sigma,
                linear: false,
            };
            match self.encode_blur(&command_buffer, source, area, blur, true) {
                Ok(texture) => {
                    self.custom.blur_targets.retain(|target| !target.busy);
                    Ok(texture)
                }
                Err(error) => {
                    self.end_backdrops();
                    Err(error)
                }
            }
        })
    }

    fn blur_target(
        &mut self,
        width: usize,
        height: usize,
        format: MTLPixelFormat,
    ) -> Result<Texture> {
        let frame = self.custom.frame;
        if let Some(target) = self.custom.blur_targets.iter_mut().find(|target| {
            !target.busy
                && target.texture.width() == width
                && target.texture.height() == height
                && target.texture.pixelFormat() == format
        }) {
            target.used = frame;
            target.busy = true;
            return Ok(target.texture.clone());
        }
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: The dimensions are positive and not larger than an existing texture's.
        unsafe {
            descriptor.setWidth(width);
            descriptor.setHeight(height);
        }
        descriptor.setPixelFormat(format);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let texture = self
            .device
            .newTextureWithDescriptor(&descriptor)
            .context("allocating blur target")?;
        self.custom.blur_targets.push(BlurTarget {
            texture: texture.clone(),
            used: frame,
            busy: true,
        });
        Ok(texture)
    }

    fn encode_blur(
        &mut self,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        source: &ProtocolObject<dyn MTLTexture>,
        area: [f32; 4],
        blur: BackdropBlur,
        overwrites_source: bool,
    ) -> Result<Texture> {
        let BackdropBlur { sigma, linear } = blur;
        let format = if linear {
            MTLPixelFormat::BGRA8Unorm_sRGB
        } else {
            MTLPixelFormat::BGRA8Unorm
        };
        if self.custom.blur[linear as usize].is_none() {
            let pipeline = |fragment: &str| {
                fullscreen_pipeline(
                    &self.device,
                    &self.pipelines.library,
                    "blur_vertex",
                    fragment,
                    format,
                )
            };
            self.custom.blur[linear as usize] = Some(BlurPipelines {
                reduce: pipeline("blur_reduce_fragment")?,
                gauss: pipeline("blur_gauss_fragment")?,
            });
        }
        let sampler = self.linear_sampler()?;
        let factor = blur_downsample_factor(sigma);
        let width = (area[2] / factor).ceil().max(1.) as usize;
        let height = (area[3] / factor).ceil().max(1.) as usize;
        let in_place = overwrites_source && factor == 1.;
        let first = if in_place {
            source.retain()
        } else {
            self.blur_target(width, height, format)?
        };
        let second = if sigma > 0. {
            Some(self.blur_target(width, height, format)?)
        } else {
            None
        };
        let pipelines = self.custom.blur[linear as usize]
            .as_ref()
            .context("missing blur pipelines")?;
        let [x, y, w, h] = area;
        let cell = [w / width as f32, h / height as f32];
        let reduce = [x, y, w, h, cell[0], cell[1], linear as u32 as f32, 0.];
        let across = [sigma * width as f32 / area[2], 0., 0., 0., 0., 1., 0., 0.];
        let down = [sigma * height as f32 / area[3], 0., 0., 0., 0., 0., 1., 0.];
        let gauss = &pipelines.gauss;
        if !in_place {
            fill(
                command_buffer,
                &pipelines.reduce,
                &sampler,
                source,
                &first,
                &reduce,
            )?;
        }
        if let Some(second) = second {
            fill(command_buffer, gauss, &sampler, &first, &second, &across)?;
            fill(command_buffer, gauss, &sampler, &second, &first, &down)?;
            for target in &mut self.custom.blur_targets {
                if std::ptr::eq(&*target.texture, &*second) {
                    target.busy = false;
                }
            }
        }
        Ok(first)
    }
}

fn fill(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    pipeline: &Pipeline,
    sampler: &Sampler,
    source: &ProtocolObject<dyn MTLTexture>,
    target: &Texture,
    uniforms: &[f32; 8],
) -> Result<()> {
    let descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color.setTexture(Some(target));
    color.setLoadAction(MTLLoadAction::DontCare);
    color.setStoreAction(MTLStoreAction::Store);
    let encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&descriptor)
        .context("creating blur encoder")?;
    encoder.setRenderPipelineState(pipeline);
    // SAFETY: Metal copies the uniforms, which match the shader's two float4, and
    // retains the textures. The three vertices need no buffer.
    unsafe {
        encoder.setFragmentBytes_length_atIndex(
            ptr::NonNull::from(uniforms).cast(),
            mem::size_of_val(uniforms),
            0,
        );
        encoder.setFragmentTexture_atIndex(Some(source), 0);
        encoder.setFragmentSamplerState_atIndex(Some(sampler), 0);
        encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    encoder.endEncoding();
    Ok(())
}

pub(super) fn draw(
    batch: &[PaintCustom],
    blurred: &[Option<Blurred>],
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    size: Size<DevicePixels>,
    depth: f64,
    damage: Option<MTLScissorRect>,
) {
    let (width, height) = (size.width.0 as u32, size.height.0 as u32);
    encoder.setFrontFacingWinding(objc2_metal::MTLWinding::CounterClockwise);
    for (index, item) in batch.iter().enumerate() {
        let blurred = blurred.get(index).and_then(Option::as_ref);
        let Some(draw) = item.data.downcast_ref::<Draw>() else {
            continue;
        };
        let (bounds, content_mask) = match &draw.backdrop {
            Some(backdrop) => (backdrop.bounds, &backdrop.content_mask),
            None => (item.bounds, &item.content_mask),
        };
        let Some([x, y, w, h]) = scissor(bounds, content_mask, width, height) else {
            continue;
        };
        let (x, y, w, h) = if let Some(damage) = damage {
            let left = x.max(damage.x as u32);
            let top = y.max(damage.y as u32);
            let right = (x + w).min((damage.x + damage.width) as u32);
            let bottom = (y + h).min((damage.y + damage.height) as u32);
            if left >= right || top >= bottom {
                continue;
            }
            (left, top, right - left, bottom - top)
        } else {
            (x, y, w, h)
        };
        encoder.setScissorRect(MTLScissorRect {
            x: x as _,
            y: y as _,
            width: w as _,
            height: h as _,
        });
        encoder.setViewport(MTLViewport {
            originX: bounds.origin.x.into(),
            originY: bounds.origin.y.into(),
            width: bounds.size.width.into(),
            height: bounds.size.height.into(),
            znear: depth,
            zfar: depth,
        });
        encoder.setRenderPipelineState(&draw.pipeline);
        unsafe {
            let ptr = ptr::NonNull::from(&*draw.uniforms).cast();
            let length = mem::size_of_val(&*draw.uniforms);
            encoder.setVertexBytes_length_atIndex(ptr, length, 4);
            encoder.setFragmentBytes_length_atIndex(ptr, length, 4);
            if !draw.vertices.is_empty() {
                encoder.setVertexBytes_length_atIndex(
                    ptr::NonNull::from(&*draw.vertices).cast(),
                    mem::size_of_val(&*draw.vertices),
                    5,
                );
            }
            for (index, input) in draw.inputs.iter().enumerate() {
                encoder.setFragmentTexture_atIndex(input.as_deref(), index);
            }
            if draw.backdrop.is_some() {
                let area = blurred.map_or([0.; 4], |blurred| blurred.area);
                encoder.setFragmentBytes_length_atIndex(
                    ptr::NonNull::from(&area).cast(),
                    mem::size_of_val(&area),
                    6,
                );
                encoder.setFragmentTexture_atIndex(blurred.map(|blurred| &*blurred.texture), 0);
            }
            encoder.setFragmentSamplerState_atIndex(Some(&draw.sampler), 0);
            encoder.drawPrimitives_vertexStart_vertexCount(
                MTLPrimitiveType::Triangle,
                0,
                draw.count,
            );
        }
    }
    encoder.setFrontFacingWinding(objc2_metal::MTLWinding::Clockwise);
    encoder.setScissorRect(MTLScissorRect {
        x: 0,
        y: 0,
        width: width as _,
        height: height as _,
    });
}
