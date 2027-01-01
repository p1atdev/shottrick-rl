//! GPUI translucent HUD overlay & interactive preview panel for PGST play-assist.

use std::time::Duration;

use gpui::{
    App, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window, actions, div, prelude::*, px, rgb, rgba,
};
use shottrick_core::{BottleKind, FemmeTrick, Phase, TrickKind};

use crate::assist::{AssistController, AssistSnapshot, required_discard_count, total_hand_size};
#[cfg(target_os = "macos")]
use crate::macos_overlay::MacOverlayWindow;
use crate::policy::targeted_glasses;

actions!(shottrick_assist, [QuitAssist, ToggleClickThrough]);

pub struct AssistHudView {
    controller: AssistController,
    snapshot: AssistSnapshot,
    track_window: bool,
    #[cfg(target_os = "macos")]
    mac_overlay: Option<MacOverlayWindow>,
}

impl AssistHudView {
    pub fn new(
        mut controller: AssistController,
        track_window: bool,
        always_on_top: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let click_through = controller.is_click_through();
        let snapshot = controller.poll_snapshot(track_window);

        #[cfg(target_os = "macos")]
        let (mut mac_overlay, initial_frame) = match MacOverlayWindow::from_gpui_window(window) {
            Ok(mut ov) => {
                ov.configure(click_through, always_on_top);
                let frame = snapshot
                    .tracked_window
                    .as_ref()
                    .and_then(|tw| ov.next_ns_frame(tw.bounds));
                (Some(ov), frame)
            }
            Err(err) => {
                eprintln!("[shottrick-assist] warning: native overlay setup skipped: {err}");
                (None, None)
            }
        };

        #[cfg(not(target_os = "macos"))]
        let _ = (click_through, always_on_top);

        // Background polling loop (50ms) for Wine window bounds tracking & live JSON state reload.
        // `AssistController` skips file parsing & ONNX inference when `(mtime, len)` / state is unchanged,
        // so 50ms polling keeps HUD updates near-instant at negligible CPU cost.
        // IMPORTANT: All `NSWindow::setFrame_display` calls run AFTER `open_window` / `update_in`
        // release GPUI's `RefCell<App>` borrow so AppKit resize/move callbacks never hit BorrowMutError.
        let entity = cx.entity().downgrade();
        #[cfg(target_os = "macos")]
        let overlay_handle = mac_overlay.as_ref().cloned();

        window
            .spawn(cx, async move |cx| {
                #[cfg(target_os = "macos")]
                if let (Some(ov), Some(frame)) = (&overlay_handle, initial_frame) {
                    // Yield once so `cx.open_window` has released its mutable `App` borrow.
                    cx.background_executor()
                        .timer(Duration::from_millis(1))
                        .await;
                    ov.apply_ns_frame(frame);
                }

                loop {
                    cx.background_executor()
                        .timer(Duration::from_millis(50))
                        .await;
                    let Ok(pending_frame) =
                        entity.update_in(cx, |this, _window, cx| this.poll_tick(cx))
                    else {
                        break;
                    };
                    #[cfg(target_os = "macos")]
                    if let (Some(ov), Some(frame)) = (&overlay_handle, pending_frame) {
                        ov.apply_ns_frame(frame);
                    }
                    #[cfg(not(target_os = "macos"))]
                    let _ = pending_frame;
                }
            })
            .detach();

        #[cfg(target_os = "macos")]
        let _ = &mut mac_overlay;

        Self {
            controller,
            snapshot,
            track_window,
            #[cfg(target_os = "macos")]
            mac_overlay,
        }
    }

    #[cfg(target_os = "macos")]
    fn poll_tick(&mut self, cx: &mut Context<Self>) -> Option<objc2_foundation::NSRect> {
        let next = self.controller.poll_snapshot(self.track_window);
        let pending_frame = match (&mut self.mac_overlay, &next.tracked_window) {
            (Some(ov), Some(tw)) => ov.next_ns_frame(tw.bounds),
            _ => None,
        };

        let changed = next.scenario_name != self.snapshot.scenario_name
            || next.public_state != self.snapshot.public_state
            || next.has_live_state != self.snapshot.has_live_state
            || next.tracked_window != self.snapshot.tracked_window
            || next.window_hint != self.snapshot.window_hint
            || next.last_error != self.snapshot.last_error
            || next.overlay_click_through != self.snapshot.overlay_click_through;

        self.snapshot = next;
        if changed {
            cx.notify();
        }
        pending_frame
    }

    #[cfg(not(target_os = "macos"))]
    fn poll_tick(&mut self, cx: &mut Context<Self>) -> Option<()> {
        let next = self.controller.poll_snapshot(self.track_window);
        let changed = next.scenario_name != self.snapshot.scenario_name
            || next.public_state != self.snapshot.public_state
            || next.has_live_state != self.snapshot.has_live_state
            || next.tracked_window != self.snapshot.tracked_window
            || next.window_hint != self.snapshot.window_hint
            || next.last_error != self.snapshot.last_error
            || next.overlay_click_through != self.snapshot.overlay_click_through;

        self.snapshot = next;
        if changed {
            cx.notify();
        }
        None
    }

    fn next_scenario(&mut self, cx: &mut Context<Self>) {
        self.controller.next_demo_scenario();
        self.snapshot = self.controller.poll_snapshot(self.track_window);
        cx.notify();
    }

    fn prev_scenario(&mut self, cx: &mut Context<Self>) {
        self.controller.prev_demo_scenario();
        self.snapshot = self.controller.poll_snapshot(self.track_window);
        cx.notify();
    }

    pub fn toggle_click_through(&mut self, cx: &mut Context<Self>) {
        let next = !self.controller.is_click_through();
        self.controller.set_click_through(next);
        #[cfg(target_os = "macos")]
        if let Some(ov) = &self.mac_overlay {
            ov.set_click_through(next);
        }
        self.snapshot = self.controller.poll_snapshot(self.track_window);
        cx.notify();
    }

    fn render_top_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let ps = &self.snapshot.public_state;
        let active_fts: Vec<&str> = FemmeTrick::ALL
            .iter()
            .filter(|&&ft| ps.active_femme_tricks.contains(ft))
            .map(|ft| ft.name())
            .collect();
        let proposed_fts: Vec<&str> = FemmeTrick::ALL
            .iter()
            .filter(|&&ft| ps.proposed_femme_tricks.contains(ft))
            .map(|ft| ft.name())
            .collect();

        let mut ft_parts = Vec::new();
        if !active_fts.is_empty() {
            ft_parts.push(active_fts.join(", "));
        } else if !proposed_fts.is_empty() {
            ft_parts.push(format!("Proposed: {}", proposed_fts.join(", ")));
        }
        if ps.active_femme_tricks.contains(FemmeTrick::Restriction)
            || ps.proposed_femme_tricks.contains(FemmeTrick::Restriction)
        {
            ft_parts.push(format!("Only:{}", ps.restricted_trick.map_or("?", |rt| rt.name())));
        }
        if ps.active_femme_tricks.contains(FemmeTrick::Astaquila) {
            ft_parts.push(format!("Asta:{}", ps.astaquila_abv));
        }
        let ft_label = if ft_parts.is_empty() {
            "None".to_string()
        } else {
            ft_parts.join(" | ")
        };

        let tracking_dot_color = if self.snapshot.tracked_window.is_some() {
            rgb(0x4ade80)
        } else {
            rgb(0xfbbf24)
        };

        let interactive = !self.snapshot.overlay_click_through;
        let show_demo_nav = interactive && !self.controller.is_live_json_mode();
        let danger_player =
            ps.player_limit > 0 && (ps.player_intox as i64) * 4 >= (ps.player_limit as i64) * 3;

        div()
            .w_full()
            .flex()
            .flex_row()
            .justify_between()
            .items_center()
            .gap_3()
            .px_4()
            .py_2()
            .rounded_lg()
            .bg(rgba(0x0f172ad9))
            .border_1()
            .border_color(rgba(0x94a3b844))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .child(div().size(px(8.0)).rounded_full().bg(tracking_dot_color))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(0xf8fafc))
                                    .child(if self.snapshot.has_live_state {
                                        format!(
                                            "PGST Assist  |  {:?}  |  R{}  Turn {}",
                                            ps.phase, ps.round, ps.turn
                                        )
                                    } else {
                                        "PGST Assist  |  Waiting for state".to_string()
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .truncate()
                            .text_color(rgb(0x94a3b8))
                            .child(self.snapshot.status_message.clone()),
                    ),
            )
            .when(self.snapshot.has_live_state, |el| {
                el.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(stat_pill(
                            "YOU",
                            format!("{}/{}", ps.player_intox, ps.player_limit),
                            if danger_player {
                                rgb(0xf87171)
                            } else {
                                rgb(0x38bdf8)
                            },
                        ))
                        .child(stat_pill(
                            "FEMME",
                            format!("{}/{}", ps.femme_intox, ps.femme_limit),
                            rgb(0xf472b6),
                        ))
                        .child(stat_pill("COINS", format!("{}", ps.coins), rgb(0xfacc15)))
                        .child(stat_pill("RULE", ft_label, rgb(0xc084fc))),
                )
            })
            .when(interactive, |el| {
                el.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .when(show_demo_nav, |nav| {
                            nav.child(
                                div()
                                    .id("prev-scenario")
                                    .px_2()
                                    .py_1()
                                    .rounded_md()
                                    .bg(rgba(0x334155cc))
                                    .text_xs()
                                    .text_color(rgb(0xe2e8f0))
                                    .cursor_pointer()
                                    .on_click(
                                        cx.listener(|this, _ev, _w, cx| this.prev_scenario(cx)),
                                    )
                                    .child("< Prev"),
                            )
                            .child(
                                div()
                                    .id("next-scenario")
                                    .px_2()
                                    .py_1()
                                    .rounded_md()
                                    .bg(rgba(0x334155cc))
                                    .text_xs()
                                    .text_color(rgb(0xe2e8f0))
                                    .cursor_pointer()
                                    .on_click(
                                        cx.listener(|this, _ev, _w, cx| this.next_scenario(cx)),
                                    )
                                    .child("Next >"),
                            )
                        })
                        .child(
                            div()
                                .id("lock-overlay")
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .bg(rgba(0x0284c7cc))
                                .text_xs()
                                .text_color(rgb(0xf8fafc))
                                .cursor_pointer()
                                .on_click(
                                    cx.listener(|this, _ev, _w, cx| this.toggle_click_through(cx)),
                                )
                                .child("Click-Through (Cmd+Shift+L)"),
                        )
                        .child(
                            div()
                                .id("quit-assist")
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .bg(rgba(0x7f1d1dcc))
                                .text_xs()
                                .text_color(rgb(0xfecaca))
                                .cursor_pointer()
                                .on_click(cx.listener(|_this, _ev, _w, cx| cx.quit()))
                                .child("Quit"),
                        ),
                )
            })
    }

    fn render_policy_panel(&self) -> impl IntoElement {
        let pred = self.snapshot.prediction.as_ref();
        let value_text = match pred {
            Some(p) => format!("{:+.3}", p.value),
            None => "N/A".to_string(),
        };
        let value_color = match pred {
            Some(p) if p.value >= 0.15 => rgb(0x4ade80),
            Some(p) if p.value <= -0.15 => rgb(0xf87171),
            _ => rgb(0xe2e8f0),
        };

        let mut actions_col = div().flex().flex_col().gap_2();
        if let Some(p) = pred {
            for (rank, act) in p.top_actions.iter().enumerate() {
                let pct = (act.prob * 100.0).clamp(0.0, 100.0);
                let is_best = rank == 0;
                let bar_w = (pct * 1.8).max(4.0);
                actions_col = actions_col.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .p_2()
                        .rounded_md()
                        .bg(if is_best {
                            rgba(0x1e3a8acc)
                        } else {
                            rgba(0x1e293baa)
                        })
                        .border_1()
                        .border_color(if is_best {
                            rgba(0x38bdf8bb)
                        } else {
                            rgba(0x47556955)
                        })
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .justify_between()
                                .items_center()
                                .gap_2()
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .text_xs()
                                        .font_weight(if is_best {
                                            FontWeight::BOLD
                                        } else {
                                            FontWeight::NORMAL
                                        })
                                        .text_color(rgb(0xf8fafc))
                                        .child(format!("#{} {}", rank + 1, act.label)),
                                )
                                .child(
                                    div()
                                        .flex_shrink_0()
                                        .text_xs()
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(if is_best {
                                            rgb(0x38bdf8)
                                        } else {
                                            rgb(0xcbd5e1)
                                        })
                                        .child(format!("{pct:.1}%")),
                                ),
                        )
                        .child(
                            div()
                                .w(px(180.0))
                                .h(px(5.0))
                                .rounded_full()
                                .bg(rgba(0x0f172acc))
                                .child(
                                    div()
                                        .w(px(bar_w))
                                        .h(px(5.0))
                                        .rounded_full()
                                        .bg(if is_best {
                                            rgb(0x38bdf8)
                                        } else {
                                            rgb(0x64748b)
                                        }),
                                ),
                        ),
                );
            }
        }

        let ps = &self.snapshot.public_state;
        let cfg = self.controller.config();

        // Compact U_pool, Hand, Passives & Intra-turn Buffs summary
        let pool_items: Vec<String> = BottleKind::ALL
            .iter()
            .filter_map(|&b| {
                let c = self.snapshot.u_pool[b.index()];
                (c > 0).then(|| format!("{}x{c}", b.name()))
            })
            .collect();
        let pool_str = if pool_items.is_empty() {
            "U_pool: (none)".to_string()
        } else {
            format!("U_pool: {}", pool_items.join(", "))
        };

        let hand_items: Vec<String> = TrickKind::ALL
            .iter()
            .filter_map(|&t| {
                let c = ps.active_hand[t.index()];
                (c > 0).then(|| format!("{}x{c}", t.name()))
            })
            .collect();
        let hand_str = if hand_items.is_empty() {
            "Hand: (empty)".to_string()
        } else {
            format!("Hand: {}", hand_items.join(", "))
        };

        let mut passive_parts = Vec::new();
        let liver_cnt: u16 = ps
            .livers_by_turn_lv
            .iter()
            .flat_map(|r| r.iter())
            .map(|&c| c as u16)
            .sum();
        if liver_cnt > 0 {
            let reduce: i32 = ps
                .livers_by_turn_lv
                .iter()
                .flat_map(|r| r.iter().enumerate())
                .map(|(lv, &c)| (c as i32) * cfg.tricks.doping_liver_reduce[lv])
                .sum();
            passive_parts.push(format!("Liver x{liver_cnt} (-{reduce})"));
        }
        let buzz_cnt: u16 = ps.bad_buzz_by_turn.iter().map(|&c| c as u16).sum();
        if buzz_cnt > 0 {
            let add = (buzz_cnt as i32) * cfg.tricks.bad_buzz_delta;
            passive_parts.push(format!("BadBuzz x{buzz_cnt} (+{add})"));
        }
        if ps.two_hand_played_lv > 0 {
            passive_parts.push(format!("TwoHand Lv{}", ps.two_hand_played_lv));
        }
        if ps.bell_played_lv > 0 {
            passive_parts.push(format!("Bell Lv{}", ps.bell_played_lv));
        }
        if ps.pukey_kiss_active_lv > 0 {
            passive_parts.push(format!("PukeyKiss Lv{}", ps.pukey_kiss_active_lv));
        }
        let doping_cnt: u16 = ps.doping_pending_by_lv.iter().map(|&c| c as u16).sum();
        if doping_cnt > 0 {
            passive_parts.push(format!("Doping +{doping_cnt}"));
        }
        let passive_str = if passive_parts.is_empty() {
            None
        } else {
            Some(format!("Effects: {}", passive_parts.join(", ")))
        };

        div()
            .w(px(270.0))
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_lg()
            .bg(rgba(0x0f172ad9))
            .border_1()
            .border_color(rgba(0x94a3b844))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(0x94a3b8))
                            .child(self.snapshot.scenario_name.clone()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(value_color)
                            .child(format!("V(s) {value_text}")),
                    ),
            )
            .child(actions_col)
            .when(self.snapshot.has_live_state, |el| {
                el.child(
                    div()
                        .pt_1()
                        .border_t_1()
                        .border_color(rgba(0x47556955))
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(div().text_xs().text_color(rgb(0xcbd5e1)).child(pool_str))
                        .child(div().text_xs().text_color(rgb(0x94a3b8)).child(hand_str))
                        .when_some(passive_str, |el, s| {
                            el.child(div().text_xs().text_color(rgb(0xfde68a)).child(s))
                        }),
                )
            })
            .when_some(self.snapshot.window_hint.clone(), |el, hint| {
                el.child(
                    div()
                        .p_2()
                        .rounded_md()
                        .bg(rgba(0x78350fcc))
                        .text_xs()
                        .text_color(rgb(0xfef3c7))
                        .child(hint),
                )
            })
            .when_some(self.snapshot.last_error.clone(), |el, err| {
                el.child(
                    div()
                        .p_2()
                        .rounded_md()
                        .bg(rgba(0x7f1d1dcc))
                        .text_xs()
                        .text_color(rgb(0xfecaca))
                        .child(err),
                )
            })
    }

    fn render_glass_strip(&self) -> impl IntoElement {
        if !self.snapshot.has_live_state {
            return div().w_full();
        }

        let phase = self.snapshot.public_state.phase;
        let show_glasses = matches!(
            phase,
            Phase::TrickPhase | Phase::PickOneGlass | Phase::PickTwoGlasses | Phase::SmashGlass
        );

        let highlighted: Vec<usize> = self
            .snapshot
            .prediction
            .as_ref()
            .and_then(|p| p.top_actions.first())
            .map(|a| targeted_glasses(a.action_id))
            .unwrap_or_default();

        if !show_glasses {
            let banner = match phase {
                Phase::BottleDecision => {
                    let offered = self
                        .snapshot
                        .public_state
                        .offered_bottles
                        .map(|b| b.name())
                        .join("  |  ");
                    match self.snapshot.public_state.displayed_bottle_cost {
                        Some(price) => format!("Offered Bottles: {offered}    •    Change: {price}"),
                        None if self.snapshot.public_state.change_price_unknown => format!("Offered Bottles: {offered}    •    Change: ?"),
                        None => format!("Offered Bottles: {offered}"),
                    }
                }
                Phase::FemmeTrickDecision => {
                    let proposed: Vec<&str> = FemmeTrick::ALL
                        .iter()
                        .filter(|&&ft| {
                            self.snapshot
                                .public_state
                                .proposed_femme_tricks
                                .contains(ft)
                        })
                        .map(|ft| ft.name())
                        .collect();
                    let mut text = format!("Proposed Femme Tricks: {}", proposed.join(" + "));
                    if let Some(cost) = self.snapshot.public_state.displayed_femme_cost {
                        text.push_str(&format!("    •    Change: {cost}"));
                    } else if self.snapshot.public_state.change_price_unknown {
                        text.push_str("    •    Change: ?");
                    }
                    text
                }
                Phase::DiscardExcess => {
                    let ps = &self.snapshot.public_state;
                    let cfg = self.controller.config();
                    let cur = total_hand_size(ps);
                    let need = required_discard_count(ps, cfg);
                    if need >= 2 {
                        format!(
                            "Discard Excess: Select {need} cards ({cur} -> {})",
                            cur.saturating_sub(need)
                        )
                    } else {
                        "Discard Excess Card Phase".to_string()
                    }
                }
                Phase::RoundTransition => format!(
                    "99 Showdowns — Round {} Cleared (Lives: {})",
                    self.snapshot.public_state.round, self.snapshot.public_state.lives
                ),
                Phase::Terminal => "Match Finished (Terminal)".to_string(),
                _ => String::new(),
            };
            return div()
                .w_full()
                .flex()
                .flex_row()
                .justify_center()
                .child(
                    div()
                        .px_4()
                        .py_2()
                        .rounded_lg()
                        .bg(rgba(0x0f172ad9))
                        .border_1()
                        .border_color(rgba(0x94a3b844))
                        .text_xs()
                        .text_color(rgb(0xe2e8f0))
                        .child(banner),
                );
        }

        let mut row = div().w_full().flex().flex_row().justify_center().gap_3();
        for g in &self.snapshot.glasses {
            let picked = self.snapshot.public_state.first_glass_pick == Some(g.index);
            let is_recommended = !picked && highlighted.contains(&g.index);
            let title = match g.revealed_bottle {
                Some(b) if g.publicly_revealed => format!("G{}: {} (PUB)", g.index + 1, b.name()),
                Some(b) => format!("G{}: {} (CHK)", g.index + 1, b.name()),
                None => format!("G{}: ???", g.index + 1),
            };
            let bless = if g.blessing_mult > 1 {
                format!("  x{}", g.blessing_mult)
            } else {
                String::new()
            };

            let safe_pct = g.prob_safe_player * 100.0;
            let lethal_pct = g.prob_lethal_femme * 100.0;
            let ok_pct = g.prob_overkill_femme * 100.0;
            let water_pct = g.prob_water * 100.0;

            row = row.child(
                div()
                    .w(px(210.0))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_3()
                    .rounded_lg()
                    .bg(if is_recommended {
                        rgba(0x0c4a6ee6)
                    } else {
                        rgba(0x0f172ad9)
                    })
                    .border_2()
                    .border_color(if is_recommended {
                        rgba(0x38bdf8ff)
                    } else {
                        rgba(0x64748b66)
                    })
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .items_center()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(rgb(0xf8fafc))
                                    .child(format!("{title}{bless}")),
                            )
                            .when(is_recommended || picked, |el| {
                                el.child(
                                    div()
                                        .px_1()
                                        .rounded_sm()
                                        .bg(rgb(0x38bdf8))
                                        .text_xs()
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(rgb(0x0f172a))
                                        .child(if picked { "PICKED" } else { "REC" }),
                                )
                            }),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xe2e8f0))
                            .child(format!(
                                "E[ABV]: {:+.1}   Water: {water_pct:.0}%",
                                g.expected_abv
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_between()
                            .text_xs()
                            .child(
                                div()
                                    .text_color(if safe_pct >= 99.0 {
                                        rgb(0x4ade80)
                                    } else if safe_pct <= 50.0 {
                                        rgb(0xf87171)
                                    } else {
                                        rgb(0xfbbf24)
                                    })
                                    .child(format!("Safe: {safe_pct:.0}%")),
                            )
                            .child(
                                div()
                                    .text_color(if lethal_pct > 0.0 {
                                        rgb(0xf472b6)
                                    } else {
                                        rgb(0x94a3b8)
                                    })
                                    .child(format!("Lethal: {lethal_pct:.0}% (OK {ok_pct:.0}%)")),
                            ),
                    ),
            );
        }
        row
    }
}

fn stat_pill(label: &str, value: String, color: gpui::Rgba) -> impl IntoElement {
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap_1()
        .px_2()
        .py_1()
        .rounded_md()
        .bg(rgba(0x1e293bcc))
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::BOLD)
                .text_color(rgb(0x94a3b8))
                .child(label.to_string()),
        )
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::BOLD)
                .text_color(color)
                .child(value),
        )
}

impl Render for AssistHudView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Keep the center area transparent so the underlying Wine game remains completely visible.
        div()
            .size_full()
            .flex()
            .flex_col()
            .justify_between()
            .p_3()
            .bg(if self.snapshot.overlay_click_through {
                rgba(0x00000000)
            } else {
                rgba(0x02061722)
            })
            .child(self.render_top_bar(cx))
            .child(
                div()
                    .w_full()
                    .flex_1()
                    .min_h_0()
                    .overflow_hidden()
                    .flex()
                    .flex_row()
                    .justify_end()
                    .items_center()
                    .py_2()
                    .child(self.render_policy_panel()),
            )
            .child(self.render_glass_strip())
    }
}

/// Helper to create the GPUI root entity cleanly from `main.rs`.
pub fn create_hud_entity(
    controller: AssistController,
    track_window: bool,
    always_on_top: bool,
    window: &mut Window,
    cx: &mut App,
) -> gpui::Entity<AssistHudView> {
    cx.new(|cx| AssistHudView::new(controller, track_window, always_on_top, window, cx))
}
