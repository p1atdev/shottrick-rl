//! `shottrick-assist`: Native macOS GPUI play-assist overlay & ONNX inference crate for PGST.

pub mod assist;
#[cfg(target_os = "macos")]
pub mod macos_overlay;
pub mod policy;
pub mod ui;
pub mod window_tracker;

pub use assist::{AssistController, AssistSnapshot, demo_scenarios};
pub use policy::{
    OnnxPolicyEngine, PolicyPrediction, PolicyRunner, RankedAction, format_action_label,
    masked_softmax, rank_legal_actions, targeted_glasses,
};
pub use window_tracker::{
    TrackedWindow, WindowQuery, WindowRect, cg_rect_to_ns_rect, find_target_window,
    find_target_window_with_hint, has_screen_recording_permission, list_on_screen_windows,
    primary_display_height, select_best_window,
};
