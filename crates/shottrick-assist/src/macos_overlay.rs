//! macOS AppKit `NSWindow` overlay helpers (floating level, click-through, deferred frame syncing).

#![cfg(target_os = "macos")]

use std::ffi::c_void;

use objc2::MainThreadMarker;
use objc2::rc::Retained;
use objc2_app_kit::{
    NSColor, NSFloatingWindowLevel, NSNormalWindowLevel, NSView, NSWindow,
    NSWindowCollectionBehavior,
};
use objc2_foundation::{NSPoint, NSRect, NSSize};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

use crate::window_tracker::{WindowRect, cg_rect_to_ns_rect, primary_display_height};

/// Handle to the native macOS `NSWindow` backing a GPUI window.
///
/// Cloning is cheap (increments the underlying Objective-C reference count) and keeps
/// `MainThreadOnly` `!Send`/`!Sync` guarantees intact via `Retained<NSWindow>`.
#[derive(Clone)]
pub struct MacOverlayWindow {
    ns_window: Retained<NSWindow>,
    last_ns_rect: Option<WindowRect>,
}

impl MacOverlayWindow {
    /// Extract the underlying `NSWindow` from a live [`gpui::Window`] on the macOS main thread.
    pub fn from_gpui_window(window: &gpui::Window) -> Result<Self, String> {
        // Explicitly verify AppKit main-thread invariant before dereferencing `NSView`.
        let _mtm = MainThreadMarker::new()
            .ok_or_else(|| "MacOverlayWindow must be created on the main thread".to_string())?;

        let handle = <gpui::Window as HasWindowHandle>::window_handle(window)
            .map_err(|e| format!("failed to obtain native window handle: {e}"))?;

        let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
            return Err("expected AppKit RawWindowHandle on macOS".to_string());
        };

        let ns_view_ptr: *const c_void = appkit.ns_view.as_ptr();
        if ns_view_ptr.is_null() {
            return Err("AppKit ns_view pointer was null".to_string());
        }

        // SAFETY: `gpui::Window` guarantees a valid live AppKit `NSView*` for the duration of this
        // call, and we verified `MainThreadMarker::new().is_some()` above.
        let ns_view: &NSView = unsafe { &*(ns_view_ptr as *const NSView) };
        let ns_window = ns_view
            .window()
            .ok_or_else(|| "NSView has no attached NSWindow".to_string())?;

        Ok(Self {
            ns_window,
            last_ns_rect: None,
        })
    }

    /// Configure transparent HUD appearance, floating level, Spaces behavior, and click-through.
    pub fn configure(&self, click_through: bool, always_on_top: bool) {
        self.ns_window.setOpaque(false);
        let clear = NSColor::clearColor();
        self.ns_window.setBackgroundColor(Some(&clear));
        self.ns_window.setHasShadow(false);
        self.ns_window.setIgnoresMouseEvents(click_through);
        self.ns_window.setMovable(!click_through);
        self.ns_window.setLevel(if always_on_top {
            NSFloatingWindowLevel
        } else {
            NSNormalWindowLevel
        });
        self.ns_window.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::FullScreenAuxiliary,
        );
    }

    /// Dynamically toggle click-through mouse event passthrough and window movability.
    pub fn set_click_through(&self, click_through: bool) {
        self.ns_window.setIgnoresMouseEvents(click_through);
        self.ns_window.setMovable(!click_through);
    }

    /// Compute the AppKit `NSRect` for `cg_rect` if it differs from the last applied frame by > 0.5 pt.
    ///
    /// Clamps minimum size **before** CoreGraphics->AppKit conversion to preserve top-edge alignment,
    /// and caches the converted AppKit rect so monitor height/arrangement changes are always caught.
    pub fn next_ns_frame(&mut self, cg_rect: WindowRect) -> Option<NSRect> {
        let clamped_cg = WindowRect {
            x: cg_rect.x,
            y: cg_rect.y,
            width: cg_rect.width.max(320.0),
            height: cg_rect.height.max(240.0),
        };
        let ns = cg_rect_to_ns_rect(clamped_cg, primary_display_height());
        if let Some(prev) = self.last_ns_rect
            && prev.approx_eq(ns, 0.5)
        {
            return None;
        }
        self.last_ns_rect = Some(ns);
        Some(NSRect::new(
            NSPoint::new(ns.x, ns.y),
            NSSize::new(ns.width, ns.height),
        ))
    }

    /// Apply a precomputed AppKit frame **outside** any active GPUI `App` borrow so AppKit's
    /// synchronous resize/move/backing-property callbacks can re-enter GPUI cleanly.
    pub fn apply_ns_frame(&self, frame: NSRect) {
        self.ns_window.setFrame_display(frame, false);
    }
}
