use super::{
    ComposeField, CpuSurface, ImeInput, LinuxA11yAdapter, Renderer, platform::PressedButtons,
    reaches_blocked_window,
};
use gpui::{
    BufferRelease, ExternalContentKinds, FileDropEvent, Modifiers, PlatformInput,
    WindowBackgroundAppearance, WindowCallbacks, WindowVisibility,
};
use std::{cell::Cell, rc::Rc};

/// What the windows of both display servers keep.
pub(super) struct WindowState<S> {
    pub(super) renderer: Option<Renderer<S>>,
    pub(super) background_appearance: WindowBackgroundAppearance,
    pub(super) visibility: WindowVisibility,
    pub(super) buffer_release: BufferRelease,
    /// Whether the window has the keyboard focus.
    pub(super) active: bool,
    pub(super) hovered: bool,
    pub(super) redraw_requested: bool,
    pub(super) a11y: LinuxA11yAdapter,
    pressed_buttons: PressedButtons,
}

impl<S: CpuSurface> WindowState<S> {
    pub(super) fn new(renderer: Option<Renderer<S>>, visibility: WindowVisibility) -> Self {
        Self {
            renderer,
            background_appearance: WindowBackgroundAppearance::Opaque,
            visibility,
            buffer_release: BufferRelease::default(),
            active: false,
            hovered: false,
            redraw_requested: false,
            a11y: LinuxA11yAdapter::default(),
            pressed_buttons: PressedButtons::default(),
        }
    }

    pub(super) fn drop_renderer(&mut self) {
        self.renderer.take();
        self.buffer_release = BufferRelease::default();
    }

    pub(super) fn needs_gpu_recovery(&self) -> bool {
        self.renderer.as_ref().is_some_and(Renderer::device_lost)
    }

    pub(super) fn release_buffers(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.release_buffers();
            self.redraw_requested = true;
        }
    }

    pub(super) fn set_active(&mut self, active: bool) {
        self.active = active;
        self.a11y.update_focus(active);
    }

    /// Returns what `input` means for the window, or `None` if a dialog keeps it from the window.
    pub(super) fn filter_input(
        &mut self,
        input: PlatformInput,
        blocked: bool,
    ) -> Option<PlatformInput> {
        if self.pressed_buttons.follow(&input, blocked)
            || !blocked
            || reaches_blocked_window(&input, self.active)
        {
            return Some(input);
        }
        if let PlatformInput::FileDrop(event) = input {
            // A drag can leave a blocked window. If a dialog opened during the drag, the window takes
            // no files, but the drag is over.
            return match event {
                FileDropEvent::Exited | FileDropEvent::Ended => {
                    Some(PlatformInput::FileDrop(event))
                }
                FileDropEvent::Submit { .. }
                | FileDropEvent::ContentSubmit { .. }
                | FileDropEvent::PromiseSubmit { .. } => {
                    Some(PlatformInput::FileDrop(FileDropEvent::Exited))
                }
                FileDropEvent::Entered { .. }
                | FileDropEvent::ContentEntered { .. }
                | FileDropEvent::PromiseEntered { .. }
                | FileDropEvent::Pending { .. } => None,
            };
        }
        None
    }
}

/// What a window calls and asks. It is outside of the state of the window, because a callback can
/// change the focus or close the window.
#[derive(Default)]
pub(crate) struct WindowEvents {
    pub(crate) callbacks: Rc<WindowCallbacks>,
    pub(super) accepted_content: Cell<ExternalContentKinds>,
}

impl WindowEvents {
    /// What other applications can drop on the window besides files.
    pub(super) fn accepted_content(&self) -> ExternalContentKinds {
        self.accepted_content.get()
    }

    pub(super) fn handle_input(&self, input: PlatformInput) {
        if self.callbacks.dispatch_input(input.clone()) {
            return;
        }
        if let PlatformInput::KeyDown(event) = input
            && event.keystroke.modifiers.is_subset_of(&Modifiers::shift())
            && let Some(key_char) = &event.keystroke.key_char
        {
            self.callbacks
                .input_handler
                .with(|input_handler| input_handler.replace_text_in_range(None, key_char));
        }
    }

    pub(super) fn handle_ime(&self, ime: ImeInput, blocked: bool) {
        // A dialog that takes the focus ends the composition, which adds no input.
        if !blocked || matches!(ime, ImeInput::UnmarkText | ImeInput::DeleteText) {
            self.callbacks
                .input_handler
                .with(|handler| ime.dispatch(handler));
        }
    }

    pub(super) fn close(&self) {
        if let Some(callback) = self.callbacks.close.take() {
            callback();
        }
    }

    pub(crate) fn is_marked(&self) -> bool {
        self.callbacks
            .input_handler
            .query(|input_handler| input_handler.marked_text_range().is_some())
            .unwrap_or(false)
    }

    pub(crate) fn compose_field(&self) -> ComposeField {
        self.callbacks
            .input_handler
            .query(ComposeField::new)
            .unwrap_or_default()
    }

    pub(crate) fn set_button_layout(&self) {
        self.callbacks
            .button_layout_changed
            .with(|callback| callback());
    }
}

/// The methods of a window that differ only in the type of its state.
macro_rules! window_methods {
    () => {
        pub(super) fn needs_gpu_recovery(&self) -> bool {
            self.state.borrow().common.needs_gpu_recovery()
        }

        pub(crate) fn request_redraw(&self) {
            self.state.borrow_mut().common.redraw_requested = true;
            self.schedule_frame();
        }

        /// Draws the window without what the GPU had, because it may have lost that.
        pub(crate) fn upload_again(&self) {
            if let Some(renderer) = &mut self.state.borrow_mut().common.renderer {
                renderer.forget_uploads();
            }
            self.request_redraw();
        }

        pub(crate) fn handle_input(&self, input: PlatformInput) {
            let blocked = self.is_blocked();
            let input = self.state.borrow_mut().common.filter_input(input, blocked);
            if let Some(input) = input {
                self.events.handle_input(input);
            }
        }

        pub(crate) fn set_hovered(&self, focus: bool) {
            self.state.borrow_mut().common.hovered = focus;
            self.callbacks
                .hover_status_change
                .with(|callback| callback(focus));
        }
    };
}
pub(super) use window_methods;

/// The methods of [`gpui::PlatformWindow`] that are the same on both display servers.
macro_rules! platform_window_methods {
    () => {
        fn bounds(&self) -> Bounds<Pixels> {
            self.0.state.borrow().bounds
        }

        fn appearance(&self) -> WindowAppearance {
            self.0.state.borrow().appearance
        }

        fn get_title(&self) -> String {
            self.0.state.borrow().title.clone()
        }

        fn is_active(&self) -> bool {
            self.0.state.borrow().common.active
        }

        fn visibility(&self) -> WindowVisibility {
            self.0.state.borrow().common.visibility
        }

        fn is_hovered(&self) -> bool {
            self.0.state.borrow().common.hovered
        }

        fn background_appearance(&self) -> WindowBackgroundAppearance {
            self.0.state.borrow().common.background_appearance
        }

        fn callbacks(&self) -> Rc<gpui::WindowCallbacks> {
            self.0.callbacks.clone()
        }

        fn accept_external_content(&self, kinds: gpui::ExternalContentKinds) {
            self.0.accepted_content.set(kinds);
        }

        fn schedule_frame(&self) {
            self.0.schedule_frame();
        }

        #[cfg(feature = "test-support")]
        fn render_to_image(&self, scene: &Scene) -> anyhow::Result<gpui::BgraImage> {
            use anyhow::Context as _;
            let mut state = self.0.state.borrow_mut();
            let background = state.common.background_appearance;
            state
                .common
                .renderer
                .as_mut()
                .context("the window's renderer was dropped")?
                .render_to_image(scene, background)
        }

        fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
            self.0
                .state
                .borrow()
                .common
                .renderer
                .as_ref()
                .expect("the renderer is only taken when the window is dropped")
                .sprite_atlas()
        }

        fn supports_backdrop_effects(&self) -> bool {
            self.0
                .state
                .borrow()
                .common
                .renderer
                .as_ref()
                .is_some_and(Renderer::supports_backdrop_effects)
        }

        fn prepare_backdrop_effect(
            &self,
            effect: &gpui::BackdropEffect,
        ) -> (gpui::EffectState, Option<gpui::EffectBuild>) {
            match &self.0.state.borrow().common.renderer {
                Some(renderer) => renderer.prepare_backdrop_effect(effect),
                None => (gpui::EffectState::Building, None),
            }
        }

        fn gpu_specs(&self) -> Option<gpui::GpuSpecs> {
            self.0.state.borrow().common.renderer.as_ref()?.gpu_specs()
        }

        fn a11y_init(&self, callbacks: gpui::A11yCallbacks) {
            let mut state = self.0.state.borrow_mut();
            let active = state.common.active;
            state.common.a11y.init(callbacks, active);
        }

        fn a11y_tree_update(&self, tree_update: accesskit::TreeUpdate) {
            self.0
                .state
                .borrow_mut()
                .common
                .a11y
                .update_tree(tree_update);
        }
    };
}
pub(super) use platform_window_methods;
