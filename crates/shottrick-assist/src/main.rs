//! Entrypoint for `shottrick-assist`: macOS GPUI HUD overlay + ONNX policy runner.

use std::path::PathBuf;

use gpui::{
    App, Application, Bounds, KeyBinding, Menu, MenuItem, WindowBackgroundAppearance, WindowBounds,
    WindowDecorations, WindowKind, WindowOptions, px, size,
};
use shottrick_assist::assist::AssistController;
use shottrick_assist::policy::{OnnxPolicyEngine, PolicyRunner};
use shottrick_assist::ui::{QuitAssist, ToggleClickThrough, create_hud_entity};
use shottrick_assist::window_tracker::{WindowQuery, list_on_screen_windows};
use shottrick_core::{GameConfig, PRESET_NAMES};

#[derive(Debug)]
struct CliArgs {
    model_path: Option<PathBuf>,
    preset: Option<String>,
    state_json: Option<PathBuf>,
    window_owner: Option<String>,
    window_title: Option<String>,
    click_through: bool,
    always_on_top: bool,
    track_window: bool,
    list_windows: bool,
    eval_once: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            model_path: None,
            preset: None,
            state_json: None,
            window_owner: Some("wine".to_string()),
            window_title: Some("PUKEY".to_string()),
            click_through: false,
            always_on_top: true,
            track_window: true,
            list_windows: false,
            eval_once: false,
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage: shottrick-assist [OPTIONS]

Options:
  --model <path.onnx>       Load exported PPO ONNX model (from training/export_onnx.py)
  --preset <name>           GameConfig preset (defaults to ONNX metadata preset or stage3_full_battle)
  --state-json <path.json>  Live-watched PublicState JSON file (hot-reloads on change)
  --window-owner <substr>   Target macOS window owner substring (default: wine)
  --window-title <substr>   Target title substring (default: PUKEY, pass '' for any)
  --overlay                 Start in click-through transparent HUD overlay mode
  --interactive             Start in interactive preview mode (default)
  --no-track                Disable target window position tracking
  --no-top                  Do not force floating always-on-top window level
  --list-windows            Print on-screen macOS windows and exit
  --eval-once               Run one headless encode + policy inference pass, print JSON, and exit
  -h, --help                Show this help

Hotkeys / Menu (macOS):
  Cmd+Shift+L               Toggle Click-Through Overlay lock
  Cmd+Q                     Quit PGST Assist"
    );
}

fn parse_cli() -> Result<CliArgs, String> {
    let mut args = CliArgs::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--model" => {
                let v = it.next().ok_or("--model requires a file path")?;
                args.model_path = Some(PathBuf::from(v));
            }
            "--preset" => {
                args.preset = Some(it.next().ok_or("--preset requires a preset name")?);
            }
            "--state-json" => {
                let v = it.next().ok_or("--state-json requires a file path")?;
                args.state_json = Some(PathBuf::from(v));
            }
            "--window-owner" => {
                let v = it.next().ok_or("--window-owner requires a string")?;
                args.window_owner = if v.is_empty() { None } else { Some(v) };
            }
            "--window-title" => {
                let v = it.next().ok_or("--window-title requires a string")?;
                args.window_title = if v.is_empty() { None } else { Some(v) };
            }
            "--overlay" => args.click_through = true,
            "--interactive" => args.click_through = false,
            "--no-track" => args.track_window = false,
            "--no-top" => args.always_on_top = false,
            "--list-windows" => args.list_windows = true,
            "--eval-once" => args.eval_once = true,
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(args)
}

fn main() {
    let args = match parse_cli() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("error: {err}");
            print_usage();
            std::process::exit(2);
        }
    };

    if args.list_windows {
        let windows = list_on_screen_windows();
        for w in &windows {
            println!(
                "id={:<6} pid={:<6} owner={:<24} title={:?} bounds=({:.0},{:.0} {:.0}x{:.0})",
                w.window_id,
                w.owner_pid,
                w.owner_name,
                w.title,
                w.bounds.x,
                w.bounds.y,
                w.bounds.width,
                w.bounds.height
            );
        }
        return;
    }

    let policy = match &args.model_path {
        Some(path) => match OnnxPolicyEngine::from_file(path) {
            Ok(engine) => PolicyRunner::Onnx(engine),
            Err(err) => {
                eprintln!("error: {err}");
                std::process::exit(1);
            }
        },
        None => PolicyRunner::UniformFallback,
    };

    // Resolve preset: explicit `--preset` > ONNX embedded `shottrick.preset` > `stage3_full_battle`.
    let resolved_preset = match (&args.preset, policy.model_preset()) {
        (Some(explicit), Some(model_p)) => {
            if explicit != model_p {
                eprintln!(
                    "[shottrick-assist] warning: explicit --preset '{explicit}' differs from ONNX metadata preset '{model_p}'"
                );
            }
            explicit.clone()
        }
        (Some(explicit), None) => explicit.clone(),
        (None, Some(model_p)) if PRESET_NAMES.contains(&model_p) => model_p.to_string(),
        (None, _) => "stage3_full_battle".to_string(),
    };

    let cfg = match GameConfig::preset(&resolved_preset) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: invalid preset '{resolved_preset}': {err}");
            std::process::exit(1);
        }
    };

    let query = WindowQuery {
        owner_contains: args.window_owner.clone(),
        title_contains: args.window_title.clone(),
        ..WindowQuery::default()
    };

    let mut controller = AssistController::new(
        cfg,
        policy,
        query,
        args.state_json.clone(),
        args.click_through,
    );

    if args.eval_once {
        let snap = controller.poll_snapshot(false);
        match serde_json::to_string_pretty(&snap) {
            Ok(json) => println!("{json}"),
            Err(err) => {
                eprintln!("error: failed to serialize snapshot: {err}");
                std::process::exit(1);
            }
        }
        if snap.last_error.is_some() || !snap.has_live_state {
            std::process::exit(1);
        }
        return;
    }

    let track_window = args.track_window;
    let always_on_top = args.always_on_top;

    Application::new().run(move |cx: &mut App| {
        cx.bind_keys([
            KeyBinding::new("cmd-q", QuitAssist, None),
            KeyBinding::new("cmd-shift-l", ToggleClickThrough, None),
        ]);
        cx.set_menus(vec![Menu {
            name: "PGST Assist".into(),
            items: vec![
                MenuItem::action("Toggle Click-Through", ToggleClickThrough),
                MenuItem::separator(),
                MenuItem::action("Quit PGST Assist", QuitAssist),
            ],
        }]);
        cx.on_action(|_: &QuitAssist, cx| cx.quit());

        let bounds = Bounds::centered(None, size(px(980.0), px(620.0)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: None,
            window_background: WindowBackgroundAppearance::Transparent,
            kind: WindowKind::PopUp,
            is_movable: !args.click_through,
            is_resizable: !args.click_through,
            window_decorations: Some(WindowDecorations::Client),
            ..Default::default()
        };

        let hud_window = cx
            .open_window(options, move |window, cx| {
                create_hud_entity(controller, track_window, always_on_top, window, cx)
            })
            .expect("failed to open GPUI assist overlay window");

        // App-level ToggleClickThrough handler works from macOS menu bar & Cmd+Shift+L
        // even when the floating overlay has `ignoresMouseEvents == true`.
        cx.on_action(move |_: &ToggleClickThrough, cx| {
            let _ = hud_window.update(cx, |hud, _window, cx| {
                hud.toggle_click_through(cx);
            });
        });

        if !args.click_through {
            cx.activate(true);
        }
    });
}
