//! Target window discovery and CoreGraphics <-> AppKit coordinate conversion for macOS Wine tracking.

use serde::{Deserialize, Serialize};

/// Window rectangle in logical points.
///
/// - CoreGraphics (`kCGWindowBounds`) uses a **top-left** primary-display origin (`y` grows downward).
/// - AppKit (`NSWindow.frame`) uses a **bottom-left** primary-display origin (`y` grows upward).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WindowRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl WindowRect {
    pub fn area(self) -> f64 {
        self.width.max(0.0) * self.height.max(0.0)
    }

    pub fn approx_eq(self, other: Self, eps: f64) -> bool {
        (self.x - other.x).abs() <= eps
            && (self.y - other.y).abs() <= eps
            && (self.width - other.width).abs() <= eps
            && (self.height - other.height).abs() <= eps
    }
}

/// Filter criteria for matching the running game window (e.g. Wine / CrossOver / Whisky).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowQuery {
    pub owner_contains: Option<String>,
    pub title_contains: Option<String>,
    pub min_width: f64,
    pub min_height: f64,
}

impl Default for WindowQuery {
    fn default() -> Self {
        Self {
            owner_contains: Some("wine".to_string()),
            title_contains: None,
            min_width: 240.0,
            min_height: 180.0,
        }
    }
}

/// Snapshot of a discovered on-screen application window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackedWindow {
    pub window_id: u32,
    pub owner_pid: i32,
    pub owner_name: String,
    pub title: String,
    /// Bounds in CoreGraphics top-left global display coordinates (logical points).
    pub bounds: WindowRect,
}

/// Convert a CoreGraphics top-left rect into an AppKit bottom-left `NSWindow` frame rect.
///
/// Both CoreGraphics and AppKit anchor their global coordinate systems to the primary display
/// (`CGMainDisplayID()` / `NSScreen.screens[0]`), so `ns_y = primary_height - (cg_y + cg_height)`
/// holds across single- and multi-monitor layouts.
pub fn cg_rect_to_ns_rect(cg: WindowRect, primary_display_height: f64) -> WindowRect {
    WindowRect {
        x: cg.x,
        y: primary_display_height - (cg.y + cg.height),
        width: cg.width,
        height: cg.height,
    }
}

/// Select the best matching window from `candidates` according to `query`.
///
/// Ranks largest area first (so a small titled Wine dialog never beats a large untitled game window),
/// breaking ties by non-empty title.
pub fn select_best_window(
    candidates: &[TrackedWindow],
    query: &WindowQuery,
) -> Option<TrackedWindow> {
    let owner_needle = query
        .owner_contains
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);
    let title_needle = query
        .title_contains
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    if owner_needle.is_none() && title_needle.is_none() {
        return None;
    }

    candidates
        .iter()
        .filter(|w| w.bounds.width >= query.min_width && w.bounds.height >= query.min_height)
        .filter(|w| match &owner_needle {
            Some(n) => w.owner_name.to_lowercase().contains(n),
            None => true,
        })
        .filter(|w| match &title_needle {
            Some(n) => w.title.to_lowercase().contains(n),
            None => true,
        })
        .max_by(|a, b| {
            let a_has_title = !a.title.trim().is_empty();
            let b_has_title = !b.title.trim().is_empty();
            a.bounds
                .area()
                .total_cmp(&b.bounds.area())
                .then_with(|| a_has_title.cmp(&b_has_title))
        })
        .cloned()
}

#[cfg(target_os = "macos")]
mod platform {
    use super::{TrackedWindow, WindowQuery, WindowRect, select_best_window};
    use core_foundation::base::{CFType, TCFType};
    use core_foundation::dictionary::CFDictionary;
    use core_foundation::number::CFNumber;
    use core_foundation::string::CFString;
    use core_graphics::display::{CGDisplay, CGRect};
    use core_graphics::window::{
        CGWindowListCopyWindowInfo, kCGNullWindowID, kCGWindowListExcludeDesktopElements,
        kCGWindowListOptionOnScreenOnly,
    };

    unsafe extern "C" {
        fn CGRectMakeWithDictionaryRepresentation(
            dict: core_foundation::dictionary::CFDictionaryRef,
            rect: *mut CGRect,
        ) -> bool;

        fn CGPreflightScreenCaptureAccess() -> bool;
    }

    fn dict_get_i64(dict: &CFDictionary<CFString, CFType>, key: &str) -> Option<i64> {
        let cf_key = CFString::new(key);
        let val = dict.find(&cf_key)?;
        val.downcast::<CFNumber>()?.to_i64()
    }

    fn dict_get_f64(dict: &CFDictionary<CFString, CFType>, key: &str) -> Option<f64> {
        let cf_key = CFString::new(key);
        let val = dict.find(&cf_key)?;
        val.downcast::<CFNumber>()?.to_f64()
    }

    fn dict_get_string(dict: &CFDictionary<CFString, CFType>, key: &str) -> Option<String> {
        let cf_key = CFString::new(key);
        let val = dict.find(&cf_key)?;
        Some(val.downcast::<CFString>()?.to_string())
    }

    fn dict_get_bounds(dict: &CFDictionary<CFString, CFType>) -> Option<WindowRect> {
        let cf_key = CFString::new("kCGWindowBounds");
        let val = dict.find(&cf_key)?;
        let bounds_dict = val.downcast::<CFDictionary>()?;
        let mut rect = CGRect::default();
        let ok = unsafe {
            CGRectMakeWithDictionaryRepresentation(bounds_dict.as_concrete_TypeRef(), &mut rect)
        };
        if !ok {
            return None;
        }
        Some(WindowRect {
            x: rect.origin.x,
            y: rect.origin.y,
            width: rect.size.width,
            height: rect.size.height,
        })
    }

    pub fn primary_display_height() -> f64 {
        CGDisplay::main().bounds().size.height
    }

    pub fn has_screen_recording_permission() -> bool {
        unsafe { CGPreflightScreenCaptureAccess() }
    }

    pub fn list_on_screen_windows() -> Vec<TrackedWindow> {
        let options = kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements;
        let raw_list = unsafe { CGWindowListCopyWindowInfo(options, kCGNullWindowID) };
        if raw_list.is_null() {
            return Vec::new();
        }

        let cf_array: core_foundation::array::CFArray<CFDictionary<CFString, CFType>> =
            unsafe { TCFType::wrap_under_create_rule(raw_list) };

        let mut windows = Vec::with_capacity(cf_array.len() as usize);
        for dict in cf_array.iter() {
            // Restrict to normal application window layer (0) with visible alpha.
            let layer = dict_get_i64(&dict, "kCGWindowLayer").unwrap_or(-1);
            if layer != 0 {
                continue;
            }
            let alpha = dict_get_f64(&dict, "kCGWindowAlpha").unwrap_or(1.0);
            if alpha <= 0.01 {
                continue;
            }
            let Some(bounds) = dict_get_bounds(&dict) else {
                continue;
            };
            let Some(window_id) = dict_get_i64(&dict, "kCGWindowNumber") else {
                continue;
            };
            let owner_pid = dict_get_i64(&dict, "kCGWindowOwnerPID").unwrap_or(0) as i32;
            let owner_name = dict_get_string(&dict, "kCGWindowOwnerName").unwrap_or_default();
            let title = dict_get_string(&dict, "kCGWindowName").unwrap_or_default();

            windows.push(TrackedWindow {
                window_id: window_id as u32,
                owner_pid,
                owner_name,
                title,
                bounds,
            });
        }

        windows
    }

    pub fn find_target_window_with_hint(
        query: &WindowQuery,
    ) -> (Option<TrackedWindow>, Option<String>) {
        let my_pid = std::process::id() as i32;
        let candidates: Vec<TrackedWindow> = list_on_screen_windows()
            .into_iter()
            .filter(|w| w.owner_pid != my_pid)
            .collect();
        let found = select_best_window(&candidates, query);
        let hint = if found.is_none()
            && query
                .title_contains
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
            && (!has_screen_recording_permission()
                || (!candidates.is_empty()
                    && candidates.iter().all(|w| w.title.trim().is_empty())))
        {
            Some(
                "Window titles appear redacted; grant macOS Screen Recording permission to match --window-title."
                    .to_string(),
            )
        } else {
            None
        };
        (found, hint)
    }

    pub fn find_target_window(query: &WindowQuery) -> Option<TrackedWindow> {
        find_target_window_with_hint(query).0
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    use super::{TrackedWindow, WindowQuery};

    pub fn primary_display_height() -> f64 {
        1080.0
    }

    pub fn has_screen_recording_permission() -> bool {
        true
    }

    pub fn list_on_screen_windows() -> Vec<TrackedWindow> {
        Vec::new()
    }

    pub fn find_target_window_with_hint(
        _query: &WindowQuery,
    ) -> (Option<TrackedWindow>, Option<String>) {
        (None, None)
    }

    pub fn find_target_window(_query: &WindowQuery) -> Option<TrackedWindow> {
        None
    }
}

pub use platform::{
    find_target_window, find_target_window_with_hint, has_screen_recording_permission,
    list_on_screen_windows, primary_display_height,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cg_to_ns_rect_conversion_handles_primary_and_secondary_monitors() {
        let primary_h = 1080.0;
        let cg = WindowRect {
            x: 100.0,
            y: 80.0,
            width: 1280.0,
            height: 720.0,
        };
        let ns = cg_rect_to_ns_rect(cg, primary_h);
        assert_eq!(ns.x, 100.0);
        assert_eq!(ns.y, 280.0); // 1080 - (80 + 720)
        assert_eq!(ns.width, 1280.0);
        assert_eq!(ns.height, 720.0);

        // Monitor stacked above primary (negative CG y => NS y above primary_h).
        let cg_upper = WindowRect {
            x: 0.0,
            y: -900.0,
            width: 1280.0,
            height: 720.0,
        };
        let ns_upper = cg_rect_to_ns_rect(cg_upper, primary_h);
        assert_eq!(ns_upper.y, 1260.0); // 1080 - (-900 + 720)
    }

    #[test]
    fn select_best_window_prefers_largest_area_over_small_titled_dialog() {
        let candidates = vec![
            TrackedWindow {
                window_id: 1,
                owner_pid: 10,
                owner_name: "wine64-preloader".into(),
                title: "Wine Popup".into(),
                bounds: WindowRect {
                    x: 0.0,
                    y: 0.0,
                    width: 300.0,
                    height: 200.0,
                },
            },
            TrackedWindow {
                window_id: 2,
                owner_pid: 10,
                owner_name: "wine64-preloader".into(),
                title: "".into(),
                bounds: WindowRect {
                    x: 120.0,
                    y: 90.0,
                    width: 1280.0,
                    height: 720.0,
                },
            },
            TrackedWindow {
                window_id: 3,
                owner_pid: 20,
                owner_name: "Safari".into(),
                title: "Wine docs".into(),
                bounds: WindowRect {
                    x: 0.0,
                    y: 0.0,
                    width: 1400.0,
                    height: 900.0,
                },
            },
        ];

        let q = WindowQuery::default();
        let best = select_best_window(&candidates, &q).unwrap();
        assert_eq!(best.window_id, 2);
    }
}
