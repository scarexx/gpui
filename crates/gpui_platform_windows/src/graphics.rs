use std::{rc::Rc, sync::Arc, thread::JoinHandle};

use anyhow::{Context as _, Result};
use gpui::{
    DevicePixels, EffectEntryPoints, EffectShader, GpuSpecs, PlatformAtlas, Scene, Size,
    WindowBackgroundAppearance,
};
use windows::Win32::Foundation::HWND;

pub(crate) const WINDOWING_REQUIRES_D3D11: &str = "Windows windowing requires the `d3d11` feature";

#[cfg(feature = "d3d11")]
pub(crate) use gpui_renderer_d3d11::D3D11Session as GraphicsSession;

#[cfg(not(feature = "d3d11"))]
#[derive(Clone)]
pub(crate) enum GraphicsSession {}

#[cfg(not(feature = "d3d11"))]
impl GraphicsSession {
    pub(crate) fn new(_disable_direct_composition: bool) -> Result<Self> {
        anyhow::bail!(WINDOWING_REQUIRES_D3D11)
    }

    pub(crate) fn device_monitor(
        &self,
        _on_recovered: impl Fn(&Self) + Send + 'static,
    ) -> fn() -> Result<()> {
        match *self {}
    }

    fn uses_direct_composition(&self) -> bool {
        match *self {}
    }
}

/// A graphics session that another thread creates while the UI thread starts the platform.
///
/// Loading the GPU driver takes most of the time until an app shows its first window.
pub(crate) struct PendingGraphics(JoinHandle<Result<GraphicsSession>>);

impl PendingGraphics {
    pub(crate) fn spawn(
        create: impl FnOnce() -> Result<GraphicsSession> + Send + 'static,
    ) -> Result<Self> {
        std::thread::Builder::new()
            .name("GraphicsSession".to_owned())
            .spawn(create)
            .map(Self)
            .context("spawning a thread for the graphics session")
    }

    /// Waits for the session.
    pub(crate) fn finish(self) -> Result<GraphicsSession> {
        self.0
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }
}

/// Hidden Win32 tests use the real window procedure without creating a swap chain.
#[derive(Clone)]
pub(crate) enum WindowGraphics {
    D3D11(GraphicsSession),
    #[cfg(test)]
    Unrendered,
    /// Fails to create a renderer, as a lost GPU device does.
    #[cfg(test)]
    Unavailable,
}

impl WindowGraphics {
    pub(crate) fn uses_direct_composition(&self) -> bool {
        match *self {
            Self::D3D11(ref session) => session.uses_direct_composition(),
            #[cfg(test)]
            Self::Unrendered | Self::Unavailable => false,
        }
    }

    pub(crate) fn create_renderer(&self, _hwnd: HWND) -> Result<GraphicsRenderer> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref session) => {
                let params = crate::direct_write::system_font_rendering_params();
                Ok(GraphicsRenderer::D3D11(
                    session.create_renderer(_hwnd, params.into())?,
                ))
            }
            #[cfg(not(feature = "d3d11"))]
            Self::D3D11(ref session) => match *session {},
            #[cfg(test)]
            Self::Unrendered => Ok(GraphicsRenderer::Unrendered),
            #[cfg(test)]
            Self::Unavailable => anyhow::bail!("graphics are unavailable"),
        }
    }
}

pub(crate) enum GraphicsRenderer {
    #[cfg(feature = "d3d11")]
    D3D11(gpui_renderer_d3d11::D3D11Renderer),
    #[cfg(test)]
    Unrendered,
}

impl GraphicsRenderer {
    #[cfg(feature = "d3d11")]
    pub(crate) fn recover(&mut self, session: &GraphicsSession) {
        match self {
            Self::D3D11(renderer) => session.recover_renderer(renderer),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    pub(crate) fn mark_drawable(&mut self) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.mark_drawable(),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    pub(crate) fn resize(&mut self, _size: Size<DevicePixels>) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.resize(_size),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    pub(crate) fn draw(
        &mut self,
        _scene: &Scene,
        _background: WindowBackgroundAppearance,
    ) -> Result<()> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.draw(_scene, _background),
            #[cfg(test)]
            Self::Unrendered => Ok(()),
        }
    }

    pub(crate) fn shows(&self, _scene: &Scene, _background: WindowBackgroundAppearance) -> bool {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => renderer.shows(_scene, _background),
            #[cfg(test)]
            Self::Unrendered => false,
        }
    }

    pub(crate) fn forget_presented_frame(&mut self) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.forget_presented_frame(),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    pub(crate) fn release_buffers(&mut self) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.release_buffers(),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    pub(crate) fn has_buffers(&self) -> bool {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => renderer.has_buffers(),
            #[cfg(test)]
            Self::Unrendered => false,
        }
    }

    #[cfg(feature = "test-support")]
    pub(crate) fn render_to_image(
        &mut self,
        _scene: &Scene,
        _background: WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.render_to_image(_scene, _background),
            #[cfg(test)]
            Self::Unrendered => anyhow::bail!("Cannot capture an unrendered test window"),
        }
    }

    pub(crate) fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => renderer.sprite_atlas(),
            #[cfg(test)]
            Self::Unrendered => Rc::new(gpui::HeadlessAtlas::default()),
        }
    }

    pub(crate) fn prepare_effect_shader(
        &self,
        shader: EffectShader,
        entry_points: EffectEntryPoints,
    ) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => renderer.prepare_effect_shader(shader, entry_points),
            #[cfg(test)]
            Self::Unrendered => _ = (shader, entry_points),
        }
    }

    pub(crate) fn supports_backdrop_effects(&self) -> bool {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => renderer.supports_backdrop_effects(),
            #[cfg(test)]
            Self::Unrendered => false,
        }
    }

    /// Whether the last frame wasn't presented, because the app has to draw it without backdrop effects.
    pub(crate) fn holds_frame(&self) -> bool {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => renderer.holds_frame(),
            #[cfg(test)]
            Self::Unrendered => false,
        }
    }

    pub(crate) fn on_effects_ready(&mut self, _callback: Arc<dyn Fn() + Send + Sync>) {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref mut renderer) => renderer.on_effects_ready(_callback),
            #[cfg(test)]
            Self::Unrendered => {}
        }
    }

    pub(crate) fn gpu_specs(&self) -> Option<GpuSpecs> {
        match *self {
            #[cfg(feature = "d3d11")]
            Self::D3D11(ref renderer) => gpui_util::ResultExt::log_err(renderer.gpu_specs()),
            #[cfg(test)]
            Self::Unrendered => None,
        }
    }
}
