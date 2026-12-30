// theme-lint: 0
//! The system file dialogs, owned by the main window on Windows and Linux.
//!
//! An unowned dialog on Windows can open behind the main window, which then
//! stops painting until the dialog closes; on Linux the desktop portal
//! needs the parent window to place the dialog over it (X11). macOS keeps
//! its free-standing panels as they were.

/// A new dialog, parented to the main window when one is known.
pub fn new() -> rfd::FileDialog {
    let dialog = rfd::FileDialog::new();
    #[cfg(not(target_os = "macos"))]
    let dialog = parent::apply(dialog);
    dialog
}

/// Remember the main window (from the creation context) for later dialogs.
#[cfg(not(target_os = "macos"))]
pub fn set_parent(
    window: &(impl raw_window_handle::HasWindowHandle + raw_window_handle::HasDisplayHandle),
) {
    parent::set(window);
}

#[cfg(target_os = "macos")]
pub fn set_parent<W>(_window: &W) {}

#[cfg(not(target_os = "macos"))]
mod parent {
    use std::cell::Cell;

    use raw_window_handle::{
        DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
        RawWindowHandle, WindowHandle,
    };

    thread_local! {
        /// Only the UI thread, which made the window, opens dialogs.
        static PARENT: Cell<Option<(RawWindowHandle, RawDisplayHandle)>> = const { Cell::new(None) };
    }

    pub(super) fn set(window: &(impl HasWindowHandle + HasDisplayHandle)) {
        let handles = window
            .window_handle()
            .ok()
            .map(|handle| handle.as_raw())
            .zip(window.display_handle().ok().map(|handle| handle.as_raw()));
        PARENT.with(|parent| parent.set(handles));
    }

    pub(super) fn apply(dialog: rfd::FileDialog) -> rfd::FileDialog {
        match PARENT.with(Cell::get) {
            Some((window, display)) => dialog.set_parent(&Parent { window, display }),
            None => dialog,
        }
    }

    /// The main window's handles, which live as long as the app.
    struct Parent {
        window: RawWindowHandle,
        display: RawDisplayHandle,
    }

    impl HasWindowHandle for Parent {
        #[allow(unsafe_code)]
        fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
            // SAFETY: eframe's one native window outlives every dialog, which
            // is modal and opened on the UI thread while the app runs.
            Ok(unsafe { WindowHandle::borrow_raw(self.window) })
        }
    }

    impl HasDisplayHandle for Parent {
        #[allow(unsafe_code)]
        fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
            // SAFETY: as above, for the window's display connection.
            Ok(unsafe { DisplayHandle::borrow_raw(self.display) })
        }
    }
}
