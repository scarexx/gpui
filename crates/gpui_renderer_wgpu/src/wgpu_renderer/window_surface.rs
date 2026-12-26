use std::ops::Deref;

/// The surface of a window. Each configuration of it makes a swapchain.
///
/// A window that isn't visible before its first frame can still change its size and transparency
/// until then. So its surface stays without a configuration, and the first frame makes the only
/// swapchain.
pub(super) struct WindowSurface {
    surface: wgpu::Surface<'static>,
    waits_for_first_frame: bool,
}

impl From<wgpu::Surface<'static>> for WindowSurface {
    fn from(surface: wgpu::Surface<'static>) -> Self {
        Self {
            waits_for_first_frame: surface.get_configuration().is_none(),
            surface,
        }
    }
}

impl WindowSurface {
    /// Applies a changed configuration, unless the first frame is still going to do that.
    pub(super) fn configure(&self, device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) {
        if !self.waits_for_first_frame {
            self.surface.configure(device, config);
        }
    }

    pub(super) fn prepare_frame(
        &mut self,
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
    ) {
        if std::mem::take(&mut self.waits_for_first_frame) {
            self.surface.configure(device, config);
        }
    }
}

impl Deref for WindowSurface {
    type Target = wgpu::Surface<'static>;

    fn deref(&self) -> &Self::Target {
        &self.surface
    }
}

/// While a window is being resized, a texture that is too small grows to a multiple of this.
const RESIZE_STEP: u32 = 256;

/// The side of the textures of a surface while its window is being resized: `current` if `drawn`
/// fits, or else more than `drawn` needs, so that the next steps fit too.
pub(super) fn side_while_resizing(drawn: u32, current: u32, max: u32) -> u32 {
    if drawn <= current {
        current
    } else {
        drawn.next_multiple_of(RESIZE_STEP).min(max).max(drawn)
    }
}

/// Whether a window stays invisible until its first frame. An X11 window shows up without one, and
/// would stay empty for longer if its first frame had to make the swapchain.
#[cfg(not(target_family = "wasm"))]
pub(super) fn appears_with_first_frame(window: raw_window_handle::RawWindowHandle) -> bool {
    matches!(window, raw_window_handle::RawWindowHandle::Wayland(_))
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::{
        WgpuAtlas, WgpuContext,
        wgpu_renderer::{RendererState, SurfaceRenderer, WgpuRendererCore},
    };
    use gpui::DevicePixels;
    use raw_window_handle::{
        DisplayHandle, HandleError, HasDisplayHandle, RawWindowHandle, WaylandWindowHandle,
        WebWindowHandle, XcbWindowHandle,
    };

    #[test]
    fn only_wayland_windows_appear_with_their_first_frame() {
        let wayland = WaylandWindowHandle::new(std::ptr::NonNull::dangling());
        assert!(appears_with_first_frame(RawWindowHandle::Wayland(wayland)));
        let xcb = XcbWindowHandle::new(std::num::NonZeroU32::MIN);
        assert!(!appears_with_first_frame(RawWindowHandle::Xcb(xcb)));
    }

    #[test]
    fn a_window_being_resized_rarely_needs_new_textures() {
        let mut side = 1000;
        let mut allocations = 0;
        for drawn in (1000..1500).chain((300..1500).rev()) {
            let next = side_while_resizing(drawn, side, 16384);
            assert!(next >= drawn && next < drawn.max(1500) + RESIZE_STEP);
            allocations += usize::from(next != side);
            side = next;
        }
        assert_eq!(allocations, 3);
        assert_eq!(side_while_resizing(16383, 16000, 16384), 16384);
        assert_eq!(side_while_resizing(2047, 1000, 2047), 2047);
    }

    type NoopSurface = (
        wgpu::Instance,
        wgpu::Adapter,
        wgpu::Device,
        wgpu::Queue,
        wgpu::Surface<'static>,
    );

    /// A surface of the backend that does nothing, which needs no window.
    fn noop_surface() -> anyhow::Result<NoopSurface> {
        #[derive(Debug)]
        struct NoDisplay;
        impl HasDisplayHandle for NoDisplay {
            fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
                Ok(DisplayHandle::web())
            }
        }

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::NOOP,
            flags: wgpu::InstanceFlags::default(),
            backend_options: wgpu::BackendOptions {
                noop: wgpu::NoopBackendOptions::enabled(),
                ..Default::default()
            },
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            display: Some(Box::new(NoDisplay)),
        });
        let window = RawWindowHandle::Web(WebWindowHandle::new(1));
        let surface = crate::wgpu_renderer::create_surface(&instance, window)?;
        gpui::block_on(async {
            let adapter = instance.request_adapter(&Default::default()).await?;
            let (device, queue) = adapter.request_device(&Default::default()).await?;
            Ok((instance, adapter, device, queue, surface))
        })
    }

    #[test]
    fn a_resized_window_gets_exact_textures_once_the_resize_ends() -> anyhow::Result<()> {
        let (instance, adapter, device, queue, surface) = noop_surface()?;
        let size = |width, height| gpui::size(DevicePixels(width), DevicePixels(height));
        let format = wgpu::TextureFormat::Bgra8Unorm;
        let alpha_mode = wgpu::CompositeAlphaMode::Opaque;
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 800,
            height: 600,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };
        let context = WgpuContext::from_native_adapter_and_device(
            instance, adapter, device, queue, false, format,
        );
        surface.configure(&context.device, &surface_config);
        let atlas = std::rc::Rc::new(WgpuAtlas::from_context(&context));
        let mut renderer = SurfaceRenderer {
            context: None,
            compositor_gpu: None,
            state: RendererState::Ready {
                surface: surface.into(),
                core: WgpuRendererCore::new(&context, atlas.clone(), format, alpha_mode),
            },
            drawn_size: size(800, 600),
            surface_config,
            is_resizing: false,
            atlas,
            transparent_alpha_mode: alpha_mode,
            opaque_alpha_mode: alpha_mode,
            transparent: false,
            max_texture_size: 4096,
            is_bgr: false,
            failed_frame_count: 0,
            device_errors: std::sync::Arc::clone(context.errors()),
            observed_error_generation: 0,
            last_surface_error: None,
            surface_lost: false,
            needs_redraw: false,
            shown: None,
        };
        let textures = |renderer: &SurfaceRenderer| {
            let RendererState::Ready { surface, .. } = &renderer.state else {
                unreachable!("the renderer is ready");
            };
            let config = surface.get_configuration().unwrap();
            size(config.width as i32, config.height as i32)
        };

        renderer.set_resizing(true);
        for (drawn, kept) in [
            (size(700, 500), size(800, 600)),
            (size(900, 600), size(1024, 600)),
            (size(1000, 300), size(1024, 600)),
        ] {
            renderer.update_drawable_size(drawn);
            renderer.drop_spare_texture_space();
            assert_eq!(textures(&renderer), kept);
            assert_eq!(renderer.frame_crop(), Some(drawn));
            assert_eq!(renderer.viewport_size(), drawn);
        }

        // The size stays the same when the resize ends, and the next frame needs exact textures.
        renderer.set_resizing(false);
        assert_eq!(renderer.frame_crop(), None);
        renderer.drop_spare_texture_space();
        assert_eq!(textures(&renderer), size(1000, 300));

        // Software adapters copy a kept frame, which is as large as the surface.
        renderer.surface_config.usage |= wgpu::TextureUsages::COPY_DST;
        renderer.set_resizing(true);
        renderer.update_drawable_size(size(640, 480));
        assert_eq!(textures(&renderer), size(640, 480));
        assert_eq!(renderer.frame_crop(), None);
        Ok(())
    }

    #[test]
    fn a_new_surface_is_configured_once() -> anyhow::Result<()> {
        let (_, _, device, _, surface) = noop_surface()?;
        // No device can draw to them, so only the last configuration tells what happened.
        device.on_uncaptured_error(std::sync::Arc::new(|_| {}));
        let config = |size| wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: wgpu::TextureFormat::Bgra8Unorm,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size,
            height: size,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: Vec::new(),
        };
        let configured = |surface: &WindowSurface| Some(surface.get_configuration()?.width);

        let mut surface = WindowSurface::from(surface);
        surface.configure(&device, &config(8));
        assert_eq!(configured(&surface), None);
        surface.prepare_frame(&device, &config(16));
        assert_eq!(configured(&surface), Some(16));

        // From then on, each change applies at once, and a frame changes nothing.
        surface.configure(&device, &config(32));
        assert_eq!(configured(&surface), Some(32));
        surface.prepare_frame(&device, &config(64));
        assert_eq!(configured(&surface), Some(32));
        Ok(())
    }

    #[test]
    fn replace_surface_releases_ready_attachments_rebuilds_on_format_change_and_keeps_errors_atomic()
    -> anyhow::Result<()> {
        use crate::{GpuContext, WgpuSurfaceConfig};
        use raw_window_handle::{HasWindowHandle, WindowHandle};
        use std::cell::RefCell;

        struct UnavailableWindow;
        impl HasWindowHandle for UnavailableWindow {
            fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
                Err(HandleError::Unavailable)
            }
        }

        let (instance, adapter, device, queue, surface) = noop_surface()?;
        let size = |width, height| gpui::size(DevicePixels(width), DevicePixels(height));
        let format = wgpu::TextureFormat::Bgra8Unorm;
        let alpha_mode = wgpu::CompositeAlphaMode::Opaque;
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 320,
            height: 240,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: Vec::new(),
        };
        let context = WgpuContext::from_native_adapter_and_device(
            instance.clone(),
            adapter,
            device,
            queue,
            false,
            format,
        );
        surface.configure(&context.device, &surface_config);
        let atlas = std::rc::Rc::new(WgpuAtlas::from_context(&context));
        let mut core = WgpuRendererCore::new(&context, atlas.clone(), format, alpha_mode);
        core.ensure_depth_texture(
            wgpu::Extent3d {
                width: 320,
                height: 240,
                depth_or_array_layers: 1,
            },
            wgpu::TextureFormat::Depth16Unorm,
        );
        assert!(core.depth_texture.is_some());

        let mut renderer = SurfaceRenderer {
            context: None,
            compositor_gpu: None,
            state: RendererState::Ready {
                surface: surface.into(),
                core,
            },
            drawn_size: size(320, 240),
            surface_config,
            is_resizing: false,
            atlas,
            transparent_alpha_mode: wgpu::CompositeAlphaMode::PreMultiplied,
            opaque_alpha_mode: alpha_mode,
            transparent: false,
            max_texture_size: u32::MAX,
            is_bgr: false,
            failed_frame_count: 0,
            device_errors: std::sync::Arc::clone(context.errors()),
            observed_error_generation: 0,
            last_surface_error: None,
            surface_lost: true,
            needs_redraw: false,
            shown: Some(Default::default()),
        };

        // Direct Ready replacement releases old surface attachments and clamps negative sizes
        // without panicking even when `max_texture_size > i32::MAX`.
        let next_raw = RawWindowHandle::Web(WebWindowHandle::new(2));
        renderer.replace_surface_raw(
            next_raw,
            WgpuSurfaceConfig {
                size: size(-10, 64),
                transparent: false,
                preferred_present_mode: None,
            },
            &instance,
        )?;
        assert_eq!(renderer.drawn_size, size(1, 64));
        assert!(!renderer.surface_lost);
        assert!(renderer.shown.is_none());
        let RendererState::Ready { core, .. } = &renderer.state else {
            unreachable!("renderer should remain ready");
        };
        assert!(core.depth_texture.is_none());

        // Switching the surface view format rebuilds pipelines even if alpha_mode is unchanged.
        let mut rgba_config = renderer.surface_config.clone();
        rgba_config.format = wgpu::TextureFormat::Rgba8Unorm;
        rgba_config.view_formats.clear();
        let next_surface = crate::wgpu_renderer::create_surface(&instance, next_raw)?;
        renderer.install_replaced_surface(
            next_surface,
            rgba_config,
            renderer.transparent_alpha_mode,
            renderer.opaque_alpha_mode,
            false,
        );
        let RendererState::Ready { core, .. } = &renderer.state else {
            unreachable!("renderer should remain ready");
        };
        assert_eq!(core.target_format, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(
            core.resources.pipelines.surface_format,
            wgpu::TextureFormat::Rgba8Unorm
        );

        // Capability negotiation failure (noop reports empty capabilities) is atomic: the
        // previous Ready surface and configuration stay intact.
        let shared: GpuContext = std::rc::Rc::new(RefCell::new(Some(context)));
        renderer.context = Some(shared);
        let saved_size = renderer.drawn_size;
        let saved_format = renderer.surface_config.format;
        let saved_transparent = renderer.transparent;
        assert!(
            renderer
                .replace_surface_raw(
                    next_raw,
                    WgpuSurfaceConfig {
                        size: size(500, 400),
                        transparent: true,
                        preferred_present_mode: Some(wgpu::PresentMode::Mailbox),
                    },
                    &instance,
                )
                .is_err()
        );
        assert!(matches!(renderer.state, RendererState::Ready { .. }));
        assert_eq!(renderer.drawn_size, saved_size);
        assert_eq!(renderer.surface_config.format, saved_format);
        assert_eq!(renderer.transparent, saved_transparent);

        // After `destroy()`, `replace_surface` rejects Released before touching state or the window.
        renderer.destroy();
        renderer.shown = Some(Default::default());
        let released_err = renderer
            .replace_surface(
                &UnavailableWindow,
                WgpuSurfaceConfig {
                    size: size(777, 555),
                    transparent: true,
                    preferred_present_mode: Some(wgpu::PresentMode::Mailbox),
                },
                &instance,
            )
            .unwrap_err();
        assert!(
            released_err.to_string().contains("released"),
            "unexpected error: {released_err:#}"
        );
        assert_eq!(renderer.drawn_size, saved_size);
        assert_eq!(renderer.surface_config.width, saved_size.width.0 as u32);
        assert_eq!(renderer.transparent, saved_transparent);
        assert!(renderer.shown.is_some());
        Ok(())
    }
}
