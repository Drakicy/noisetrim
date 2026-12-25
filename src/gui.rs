use std::{
    collections::{BTreeMap, VecDeque},
    time::Duration,
};

use eframe::egui::{
    self, Align, Align2, Button, Color32, CornerRadius, FontId, Frame, Layout, Margin, Rect,
    Response, RichText, Sense, Shape, Stroke, StrokeKind, Ui, Vec2, WidgetInfo, WidgetType, pos2,
    vec2,
};
use serde::{Deserialize, Serialize};

use noisetrim::{
    audio::{Devices, Dropouts, EchoStatus, Listener, Route, Session, State},
    dsp::{
        FLOOR_DB, FULL_ATTENUATION_DB, Levels, MAX_OUTPUT_GAIN_DB, MIN_OUTPUT_GAIN_DB, Params, RATE,
    },
};

use crate::{
    APP_NAME, WINDOW_HEIGHT, WINDOW_WIDTH,
    reopen::Reopen,
    startup,
    tray::Tray,
    updates::{Status, Updates, releases_url},
};

const BG: Color32 = Color32::from_rgb(15, 20, 32);
const CARD: Color32 = Color32::from_rgb(24, 31, 47);
const BORDER: Color32 = Color32::from_rgb(46, 58, 79);
const BUTTON: Color32 = Color32::from_rgb(39, 51, 72);
const BUTTON_HOVER: Color32 = Color32::from_rgb(51, 66, 94);
const FIELD: Color32 = Color32::from_rgb(12, 17, 28);
const FIELD_HOVER: Color32 = Color32::from_rgb(20, 27, 43);
const LISTEN_COLOR: Color32 = Color32::from_rgb(255, 215, 101);
const GRID: Color32 = Color32::from_rgb(35, 44, 62);
const TEXT: Color32 = Color32::from_rgb(239, 244, 254);
const MUTED: Color32 = Color32::from_rgb(162, 175, 199);
const IN: Color32 = Color32::from_rgb(153, 165, 255);
const OUT: Color32 = Color32::from_rgb(92, 224, 184);
const INPUT_FILL: Color32 = Color32::from_rgba_unmultiplied_const(IN.r(), IN.g(), IN.b(), 80);
const OUTPUT_LINE_WIDTH: f32 = 2.5;
const WARNING: Color32 = Color32::from_rgb(255, 181, 139);
const SURFACE_RADIUS: CornerRadius = CornerRadius::same(8);
const SWITCH_MARGIN: i8 = 2;
const SWITCH_BORDER: u8 = 1;
const SWITCH_PADDING: f32 = 2.0 * (SWITCH_MARGIN as f32 + SWITCH_BORDER as f32);
const SWITCH_SEGMENT_GAP: f32 = 2.0;
const ON_OFF_SEGMENT_SIZE: Vec2 = vec2(37.0, 22.0);
const SWITCH_SEGMENT_RADIUS: CornerRadius =
    CornerRadius::same(SURFACE_RADIUS.nw - SWITCH_MARGIN as u8 - SWITCH_BORDER);
const WINDOW_MARGIN: Margin = Margin::symmetric(18, 12);
const PROCESSING_WIDTH: f32 = 350.0;
const PARAMETER_LABEL_WIDTH: f32 = 105.0;
const PARAMETER_VALUE_WIDTH: f32 =
    2.0 * ON_OFF_SEGMENT_SIZE.x + SWITCH_SEGMENT_GAP + SWITCH_PADDING;
const CONTROL_ROW_HEIGHT: f32 = 28.0;
const DEVICE_LABEL_WIDTH: f32 = 100.0;
const MODE_SEGMENT_SIZE: Vec2 = vec2(47.0, 31.0);
const MODE_SWITCH_WIDTH: f32 =
    3.0 * MODE_SEGMENT_SIZE.x + 2.0 * SWITCH_SEGMENT_GAP + SWITCH_PADDING;
const CONTROL_HEADER_HEIGHT: f32 = 39.0;
const STAGE_HEADER_HEIGHT: f32 = 28.0;
const STAGE_TITLE_SIZE: f32 = 15.0;
const STAGE_GRAPH_HEIGHT: f32 = 90.5;
const TEST_ECHO_HELP: &str = "Echo cancellation is inactive in Test because Test plays your microphone through the default output. Use On to apply echo cancellation.";
const HISTORY: usize = 120;
const DISPLAY_FLOOR_DB: f32 = -60.0;
const DBFS_TICKS: [(f32, &str); 7] = [
    (DISPLAY_FLOOR_DB, "−60"),
    (-50.0, "−50"),
    (-40.0, "−40"),
    (-30.0, "−30"),
    (-20.0, "−20"),
    (-10.0, "−10"),
    (0.0, "0"),
];
const SETTINGS_KEY: &str = "mic-cleaner-preferences";

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Preferences {
    input: Option<String>,
    route: Option<Route>,
    speaker: Option<String>,
    listeners: BTreeMap<String, String>,
    params: Params,
    power_on: bool,
    automatic_update_checks: bool,
}

impl Preferences {
    fn listener_for_output(&self, output: &str) -> Listener {
        if let Some(recording) = self.listeners.get(output) {
            return Listener::Device(recording.clone());
        }
        Listener::default()
    }

    fn set_listener_for_output(&mut self, output: &str, listener: Listener) {
        if let Listener::Device(id) = listener {
            self.listeners.insert(output.to_owned(), id);
        } else {
            self.listeners.remove(output);
        }
    }
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            input: None,
            route: Route::default_route(),
            speaker: None,
            listeners: BTreeMap::new(),
            params: Params::default(),
            power_on: false,
            automatic_update_checks: true,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    On,
    Test,
}

fn can_install(mode: Mode, pending_start: bool, session: Option<State>) -> bool {
    !pending_start
        && matches!(
            (mode, session),
            (Mode::Off, None) | (Mode::On, Some(State::WaitingForListener))
        )
}

pub struct NoiseTrim {
    icon: egui::TextureHandle,
    tray: Tray,
    fit_initial_window: bool,
    preferences: Preferences,
    devices: Devices,
    session: Option<Session>,
    mode: Mode,
    pending_start: bool,
    history: VecDeque<Levels>,
    meter: f32,
    startup_enabled: Option<bool>,
    startup_error: Option<String>,
    updates: Updates,
    error: Option<String>,
}

impl NoiseTrim {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        icon: &egui::IconData,
        start_in_tray: bool,
        reopen: Option<Reopen>,
    ) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.override_text_color = Some(TEXT);
        visuals.panel_fill = BG;
        visuals.window_fill = CARD;
        visuals.window_corner_radius = SURFACE_RADIUS;
        visuals.menu_corner_radius = SURFACE_RADIUS;
        visuals.window_stroke = Stroke::new(1.0, BORDER);
        visuals.extreme_bg_color = BG;
        visuals.selection.bg_fill = Color32::from_rgb(49, 64, 106);
        visuals.widgets.inactive.bg_fill = BUTTON;
        visuals.widgets.inactive.weak_bg_fill = BUTTON;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER);
        visuals.widgets.hovered.bg_fill = BUTTON_HOVER;
        visuals.widgets.hovered.weak_bg_fill = BUTTON_HOVER;
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, IN);
        visuals.widgets.active.bg_fill = BUTTON_HOVER;
        visuals.widgets.active.weak_bg_fill = BUTTON_HOVER;
        visuals.widgets.active.bg_stroke = Stroke::new(1.0, OUT);
        for widget in [
            &mut visuals.widgets.inactive,
            &mut visuals.widgets.hovered,
            &mut visuals.widgets.active,
            &mut visuals.widgets.open,
        ] {
            widget.corner_radius = SURFACE_RADIUS;
        }
        cc.egui_ctx.set_theme(egui::Theme::Dark);
        cc.egui_ctx.set_visuals(visuals);
        cc.egui_ctx.style_mut_of(egui::Theme::Dark, |style| {
            style.spacing.item_spacing = vec2(8.0, 9.0);
            style.spacing.button_padding = vec2(9.0, 6.0);
            style.spacing.interact_size.y = 25.0;
            style
                .text_styles
                .insert(egui::TextStyle::Body, FontId::proportional(14.0));
            style
                .text_styles
                .insert(egui::TextStyle::Button, FontId::proportional(14.0));
        });

        let mut preferences: Preferences = cc
            .storage
            .and_then(|store| eframe::get_value(store, SETTINGS_KEY))
            .unwrap_or_default();
        if preferences.route == Some(Route::VirtualMic) {
            preferences.route = Route::default_route();
        }
        let tray = Tray::new(cc, icon, start_in_tray, reopen);
        let icon = cc.egui_ctx.load_texture(
            "NoiseTrim icon",
            egui::ColorImage::from_rgba_unmultiplied(
                [icon.width as usize, icon.height as usize],
                &icon.rgba,
            ),
            egui::TextureOptions::LINEAR.with_mipmap_mode(Some(egui::TextureFilter::Linear)),
        );
        let mut app = Self {
            icon,
            tray,
            fit_initial_window: true,
            mode: if preferences.power_on {
                Mode::On
            } else {
                Mode::Off
            },
            pending_start: preferences.power_on,
            preferences,
            devices: Devices::default(),
            session: None,
            history: VecDeque::with_capacity(HISTORY),
            meter: FLOOR_DB,
            startup_enabled: None,
            startup_error: None,
            updates: Updates::default(),
            error: None,
        };
        app.preferences.params = app.preferences.params.sanitized();
        app.refresh_startup_setting();
        app.refresh_devices();
        app
    }

    fn refresh_devices(&mut self) {
        self.devices = Devices::query();
        // A virtual cable can become the Windows default recording device.
        // Choose the physical microphone explicitly on Windows.
        #[cfg(not(target_os = "windows"))]
        if self.preferences.input.is_none() {
            self.preferences.input = self.devices.default_input.clone();
        }
    }

    fn select_paired_listener(&mut self) {
        #[cfg(target_os = "windows")]
        if let Some(Route::Hardware(output)) = &self.preferences.route
            && let Some(recording) =
                noisetrim::audio::detect_listener(output, self.preferences.input.as_deref())
        {
            let output = output.clone();
            self.preferences
                .set_listener_for_output(&output, Listener::Device(recording));
        }
    }

    fn state(&self) -> Option<State> {
        self.session.as_ref().map(|session| session.state)
    }

    fn has_input(&self) -> bool {
        self.preferences
            .input
            .as_ref()
            .is_some_and(|id| self.devices.inputs.iter().any(|device| device.id == *id))
    }

    fn listener_id(&self) -> Option<&str> {
        let Some(Route::Hardware(output)) = &self.preferences.route else {
            return None;
        };
        self.preferences.listeners.get(output).map(String::as_str)
    }

    fn listener_available(&self) -> bool {
        self.listener_id().is_none_or(|id| {
            self.preferences.input.as_deref() != Some(id)
                && self.devices.listeners.iter().any(|device| device.id == id)
        })
    }

    fn can_start(&self) -> bool {
        self.has_input()
            && self.listener_available()
            && match &self.preferences.route {
                Some(Route::Hardware(id)) => {
                    self.devices.outputs.iter().any(|device| device.id == *id)
                }
                Some(Route::VirtualMic) => Route::default_route().is_some(),
                None => false,
            }
    }

    fn set_mode(&mut self, mode: Mode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        self.preferences.power_on = mode == Mode::On;
        self.pending_start = mode != Mode::Off;
        self.error = None;
        if let Some(session) = &mut self.session {
            session.stop();
        }
    }

    fn start_pending_session(&mut self, ctx: &egui::Context) {
        if !self.pending_start || self.session.is_some() {
            return;
        }
        let Some(input) = &self.preferences.input else {
            return;
        };
        let ctx = ctx.clone();
        let wake = move || ctx.request_repaint();
        let (route, listener, speaker) = match (self.mode, &self.preferences.route) {
            (Mode::On, Some(route)) => {
                let listener = match route {
                    Route::Hardware(output) => self.preferences.listener_for_output(output),
                    Route::VirtualMic => Listener::Continuous,
                };
                (
                    Some(route.clone()),
                    listener,
                    self.preferences.speaker.clone(),
                )
            }
            (Mode::Test, _) => (None, Listener::Continuous, None),
            _ => return,
        };
        let result = Session::start_routed(
            input.clone(),
            route,
            listener,
            speaker,
            self.preferences.params,
            wake,
        );
        self.pending_start = false;
        self.history.clear();
        self.meter = FLOOR_DB;
        self.error = None;
        match result {
            Ok(session) => self.session = Some(session),
            Err(error) => self.error = Some(format!("{error:#}")),
        }
    }

    fn update_audio(&mut self, ctx: &egui::Context) {
        let mut reconnected = false;
        if let Some(session) = &mut self.session {
            let visible = !self.tray.hidden();
            session.set_metering(visible);
            let previous = session.state;
            session.update(self.preferences.params);
            reconnected = previous == State::Reconnecting
                && matches!(session.state, State::Running | State::WaitingForListener);
            while let Ok(levels) = session.levels.pop() {
                if visible {
                    if self.history.len() == HISTORY {
                        self.history.pop_front();
                    }
                    self.history.push_back(levels);
                }
            }
            if visible && session.state == State::Running {
                self.meter = session.output_db().max(self.meter - 2.0);
            } else {
                self.meter = FLOOR_DB;
                if !visible || previous == State::Running {
                    self.history.clear();
                }
            }
            if session.is_finished() {
                if let Some(error) = session.error.take() {
                    self.error = Some(error);
                }
                self.session = None;
                self.history.clear();
                self.meter = FLOOR_DB;
            } else if session.state == State::Running {
                if visible {
                    ctx.request_repaint_after(Duration::from_millis(50));
                }
            } else if matches!(
                session.state,
                State::Starting | State::Stopping | State::Failed
            ) {
                ctx.request_repaint_after(Duration::from_millis(100));
            }
        }
        if reconnected {
            self.refresh_devices();
        }
    }

    fn body(&mut self, ui: &mut Ui) {
        let gap = 14.0;
        let available = ui.available_width() - gap;
        let controls = available - PROCESSING_WIDTH;
        // The extra space can be used by a warning when one needs to be shown.
        let section_gap = if self.error.is_some() || self.startup_error.is_some() {
            0.0
        } else {
            7.0
        };
        let height = ui
            .available_height()
            .min(WINDOW_HEIGHT - WINDOW_MARGIN.sum().y);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (width, draw_controls) in [(controls, true), (PROCESSING_WIDTH, false)] {
                ui.allocate_ui_with_layout(
                    vec2(width, height),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(width);
                        ui.spacing_mut().item_spacing = vec2(8.0, 5.0);
                        ui.allocate_ui_with_layout(
                            vec2(width, 31.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                if draw_controls {
                                    self.heading(ui);
                                } else {
                                    Self::graph_legend(ui);
                                }
                            },
                        );
                        ui.add_space(2.0);
                        if draw_controls {
                            self.controls(ui, section_gap);
                            self.app_settings(ui);
                        } else {
                            self.stages(ui, section_gap);
                        }
                    },
                );
            }
        });
    }

    fn heading(&self, ui: &mut Ui) {
        ui.image((self.icon.id(), vec2(31.0, 31.0)));
        ui.label(RichText::new(APP_NAME).size(21.0).strong());
    }

    fn controls(&mut self, ui: &mut Ui, section_gap: f32) {
        let state = self.state();
        let (title, help, status) = match state {
            Some(State::Starting) => ("Starting…", "Preparing the audio models", IN),
            Some(State::Reconnecting) => (
                "Reconnecting audio",
                "Waiting for your selected audio devices.",
                IN,
            ),
            Some(State::WaitingForListener) => (
                "Waiting for listener",
                "Select the cleaned microphone in your other app.",
                IN,
            ),
            Some(State::Running) if self.mode == Mode::Test => (
                "Testing microphone",
                "Playing cleaned audio through your default output.",
                LISTEN_COLOR,
            ),
            Some(State::Running) => ("Processing audio", "Your cleaned microphone is live.", OUT),
            Some(State::Stopping) => ("Stopping…", "Closing audio streams", MUTED),
            Some(State::Failed) => ("Audio stopped", "Review the error below.", WARNING),
            None if self.mode != Mode::Off && self.error.is_some() => (
                "Audio stopped",
                "Select Off, then choose a mode to retry.",
                WARNING,
            ),
            None if self.mode == Mode::On && !self.listener_available() => (
                "Listener unavailable",
                "Choose a listener device different from Input device.",
                WARNING,
            ),
            None if self.mode == Mode::On && !self.can_start() => (
                "Mic unavailable",
                "Connect a microphone and choose an output.",
                WARNING,
            ),
            #[cfg(target_os = "windows")]
            None if self.preferences.route.is_none() => (
                "Microphone off",
                "For calls, choose a virtual cable as the output.",
                MUTED,
            ),
            None if !self.can_start() => (
                "Microphone off",
                "Connect a microphone and choose an output.",
                MUTED,
            ),
            None => (
                "Microphone off",
                "Turn on when you’re ready to route audio.",
                MUTED,
            ),
        };

        card().show(ui, |ui| {
            let row_size = vec2(ui.available_width(), CONTROL_HEADER_HEIGHT);
            ui.set_min_size(row_size);
            ui.allocate_ui_with_layout(row_size, Layout::left_to_right(Align::Center), |ui| {
                let (dot, response) = ui.allocate_exact_size(vec2(7.0, 7.0), Sense::hover());
                ui.painter().circle_filled(dot.center(), 3.5, status);
                response.on_hover_text(help);
                let title_width =
                    (ui.available_width() - MODE_SWITCH_WIDTH - ui.spacing().item_spacing.x)
                        .max(0.0);
                column_label(ui, RichText::new(title).size(17.0).strong(), title_width)
                    .on_hover_text(help);
                if let Some(mode) = mode_switch(ui, self.mode, self.can_start(), self.has_input()) {
                    self.set_mode(mode);
                    ui.ctx().request_repaint();
                }
            });
        });
        if let Some(error) = &self.error {
            ui.add(egui::Label::new(RichText::new(error).size(12.0).color(WARNING)).truncate())
                .on_hover_text(error);
        }

        ui.add_space(section_gap);
        ui.add_enabled_ui(self.session.is_none(), |ui| self.routing(ui));
        ui.add_space(section_gap);
        card().show(ui, |ui| {
            let live = if self
                .session
                .as_ref()
                .is_some_and(|s| s.state == State::Running)
            {
                self.meter
            } else {
                FLOOR_DB
            };
            level_meter(
                ui,
                live,
                self.session.as_ref().map(Session::dropouts),
                &mut self.preferences.params.output_gain_db,
            );
        });
        ui.add_space(section_gap);
    }

    fn routing(&mut self, ui: &mut Ui) {
        let output_label = self
            .preferences
            .route
            .as_ref()
            .map(|route| route.label(&self.devices.outputs))
            .unwrap_or_else(|| "Choose output".into());
        #[cfg(target_os = "windows")]
        let output_help =
            "Choose the cable’s playback device. In your other app, choose its recording device.";
        #[cfg(not(target_os = "windows"))]
        let output_help = "Where to send processed audio";
        card().show(ui, |ui| {
            let gap = ui.spacing().item_spacing.x;
            let width = (ui.available_width() - DEVICE_LABEL_WIDTH - gap).max(0.0);
            egui::Grid::new("routes")
                .num_columns(2)
                .spacing(vec2(gap, 7.0))
                .show(ui, |ui| {
                    let mut output_selected = false;
                    column_label(
                        ui,
                        RichText::new("Input device").color(MUTED),
                        DEVICE_LABEL_WIDTH,
                    )
                    .on_hover_text("Microphone to capture");
                    let input_label = self
                        .preferences
                        .input
                        .as_ref()
                        .and_then(|id| {
                            self.devices
                                .inputs
                                .iter()
                                .find(|endpoint| endpoint.id == *id)
                        })
                        .map(|endpoint| endpoint.name.as_str())
                        .unwrap_or(if self.preferences.input.is_some() {
                            "Unavailable microphone"
                        } else {
                            "Choose microphone"
                        });
                    let input = editable(ui, |ui| {
                        egui::ComboBox::from_id_salt("input-device")
                            .selected_text(input_label)
                            .truncate()
                            .width(width)
                            .show_ui(ui, |ui| {
                                if self.devices.inputs.is_empty() {
                                    ui.label("No microphones found");
                                }
                                for endpoint in &self.devices.inputs {
                                    ui.selectable_value(
                                        &mut self.preferences.input,
                                        Some(endpoint.id.clone()),
                                        &endpoint.name,
                                    );
                                }
                            })
                    });
                    input.response.widget_info(|| {
                        WidgetInfo::labeled(WidgetType::ComboBox, ui.is_enabled(), "Input device")
                    });
                    ui.end_row();

                    column_label(
                        ui,
                        RichText::new("Output device").color(MUTED),
                        DEVICE_LABEL_WIDTH,
                    )
                    .on_hover_text(output_help);
                    let output = editable(ui, |ui| {
                        egui::ComboBox::from_id_salt("output-device")
                            .selected_text(output_label)
                            .truncate()
                            .width(width)
                            .show_ui(ui, |ui| {
                                if let Some(route) = Route::default_route() {
                                    ui.selectable_value(
                                        &mut self.preferences.route,
                                        Some(route.clone()),
                                        route.label(&[]),
                                    );
                                }
                                for endpoint in &self.devices.outputs {
                                    output_selected |= ui
                                        .selectable_value(
                                            &mut self.preferences.route,
                                            Some(Route::Hardware(endpoint.id.clone())),
                                            &endpoint.name,
                                        )
                                        .clicked();
                                }
                            })
                    });
                    output.response.widget_info(|| {
                        WidgetInfo::labeled(WidgetType::ComboBox, ui.is_enabled(), "Output device")
                    });
                    ui.end_row();
                    if output_selected {
                        self.select_paired_listener();
                    }
                    self.listener_picker(ui, width);
                });
        });
    }

    fn listener_picker(&mut self, ui: &mut Ui, width: f32) {
        let preferences = &mut self.preferences;
        let devices = &self.devices.listeners;
        let built_in = preferences.route == Some(Route::VirtualMic);
        let help = if built_in {
            "NoiseTrim opens the microphone when another app records from it."
        } else if cfg!(target_os = "windows") {
            "Choose the recording device your other app uses. NoiseTrim detects a unique pair. Choose None to process continuously while On."
        } else {
            "Choose the recording device your other app uses, or None to process continuously while On."
        };
        let label = column_label(
            ui,
            RichText::new("Listener device").color(MUTED),
            DEVICE_LABEL_WIDTH,
        )
        .on_hover_text(help);
        if built_in {
            Frame::new()
                .inner_margin(Margin::symmetric(9, 0))
                .show(ui, |ui| {
                    column_label(
                        ui,
                        RichText::new(Route::VirtualMic.label(&[])),
                        width - 18.0,
                    )
                    .labelled_by(label.id)
                    .on_hover_text(help);
                });
            ui.end_row();
            return;
        }
        let output = match &preferences.route {
            Some(Route::Hardware(id)) => Some(id),
            _ => None,
        };
        let current = output.map_or(Listener::Continuous, |id| {
            preferences.listener_for_output(id)
        });
        let text = match &current {
            Listener::Device(id) if Some(id) == preferences.input.as_ref() => {
                "Choose another listener"
            }
            Listener::Device(id) => devices
                .iter()
                .find(|endpoint| endpoint.id == *id)
                .map_or("Unavailable listener", |endpoint| endpoint.name.as_str()),
            Listener::Continuous => "None",
        };
        let mut selected = current.clone();
        ui.add_enabled_ui(preferences.route.is_some(), |ui| {
            editable(ui, |ui| {
                egui::ComboBox::from_id_salt("listener-device")
                    .selected_text(text)
                    .truncate()
                    .width(width)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut selected, Listener::Continuous, "None");
                        for endpoint in devices {
                            if preferences.input.as_ref() != Some(&endpoint.id) {
                                ui.selectable_value(
                                    &mut selected,
                                    Listener::Device(endpoint.id.clone()),
                                    &endpoint.name,
                                );
                            }
                        }
                    })
                    .response
                    .labelled_by(label.id)
                    .on_hover_text(help);
            });
        });
        if let Some(output) = output
            && selected != current
        {
            let output = output.clone();
            preferences.set_listener_for_output(&output, selected);
        }
        ui.end_row();
    }

    fn graph_legend(ui: &mut Ui) {
        let (input_swatch, _) = ui.allocate_exact_size(vec2(13.0, 7.0), Sense::hover());
        ui.painter().rect_filled(input_swatch, 1, INPUT_FILL);
        ui.label(RichText::new("Input").size(12.0).color(MUTED));
        ui.add_space(7.0);
        let (output_swatch, _) = ui.allocate_exact_size(vec2(13.0, 7.0), Sense::hover());
        ui.painter().line_segment(
            [output_swatch.left_center(), output_swatch.right_center()],
            Stroke::new(OUTPUT_LINE_WIDTH, OUT),
        );
        ui.label(RichText::new("Output").size(12.0).color(MUTED));
    }

    fn speaker_picker(&mut self, ui: &mut Ui) {
        let endpoints = self.devices.echo_speakers.iter().filter(|endpoint| {
            !matches!(&self.preferences.route, Some(Route::Hardware(out)) if *out == endpoint.id)
        });
        let selected = &mut self.preferences.speaker;
        let label = match selected {
            Some(id) => endpoints
                .clone()
                .find(|endpoint| endpoint.id == *id)
                .map_or("Speaker unavailable", |endpoint| endpoint.name.as_str()),
            None => "System default",
        };
        let testing = self.mode == Mode::Test;
        let status = self
            .session
            .as_ref()
            .filter(|s| {
                self.mode == Mode::On
                    && self.preferences.params.echo_cancel
                    && s.state == State::Running
            })
            .map(Session::echo_status);
        let unavailable = status == Some(EchoStatus::Unavailable);
        let waiting = status == Some(EchoStatus::Waiting);
        let live;
        let help = if testing {
            TEST_ECHO_HELP
        } else if waiting {
            "The speaker device is open. Echo cancellation will resume when playback reaches NoiseTrim."
        } else if unavailable {
            "The playback reference is unavailable. Switch the microphone off to change the speaker device."
        } else if let Some(session) = self.session.as_ref()
            && status == Some(EchoStatus::Receiving)
        {
            let delay = echo_delay_ms(session.echo_delay_samples());
            live = format!(
                "Echo cancellation adds {delay} of buffering. This excludes noise reduction and device buffers.\n\nSwitch the microphone off to change the speaker device."
            );
            &live
        } else if self.session.is_some() {
            "Switch the microphone off to change the speaker device."
        } else {
            "Choose where you hear the call or other audio that leaks into the mic."
        };
        control_row(ui, |ui| {
            let name = parameter_label(ui, "Speaker device").on_hover_text(help);
            let width = ui.available_width();
            ui.add_enabled_ui(self.session.is_none() && !testing, |ui| {
                editable(ui, |ui| {
                    egui::ComboBox::from_id_salt("echo-speaker")
                        .selected_text(if testing {
                            "Inactive in Test"
                        } else if waiting {
                            "Waiting for playback"
                        } else if unavailable {
                            "Speaker unavailable"
                        } else {
                            label
                        })
                        .truncate()
                        .width(width)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(selected, None, "System default");
                            for endpoint in endpoints {
                                ui.selectable_value(
                                    selected,
                                    Some(endpoint.id.clone()),
                                    &endpoint.name,
                                );
                            }
                        })
                        .response
                        .labelled_by(name.id)
                        .on_disabled_hover_text(help)
                        .on_hover_text(help);
                });
            });
        });
    }

    fn stages(&mut self, ui: &mut Ui, section_gap: f32) {
        // Share the height of the two card gaps between the graphs.
        let graph_height = STAGE_GRAPH_HEIGHT - section_gap;
        let params = &mut self.preferences.params;
        card().show(ui, |ui| {
            stage_header(ui, "Rumble filter", &mut params.high_pass)
                .on_hover_text("Reduces low-frequency rumble picked up by the microphone.");
            slider(
                ui,
                "Cutoff",
                egui::Slider::new(&mut params.cutoff, 40.0..=200.0)
                    .fixed_decimals(0)
                    .suffix(" Hz"),
            );
        });
        ui.add_space(section_gap);
        card().show(ui, |ui| {
            if self.mode == Mode::Test {
                let mut echo_active = false;
                ui.add_enabled_ui(false, |ui| {
                    stage_header(ui, "Echo cancellation", &mut echo_active)
                        .on_disabled_hover_text(TEST_ECHO_HELP);
                });
                graph(ui, &VecDeque::new(), 0, graph_height);
            } else {
                stage_header(
                    ui,
                    "Echo cancellation",
                    &mut self.preferences.params.echo_cancel,
                );
                graph(ui, &self.history, 0, graph_height);
            }
            self.speaker_picker(ui);
        });
        ui.add_space(section_gap);
        let params = &mut self.preferences.params;
        card().show(ui, |ui| {
            stage_header(ui, "Noise reduction", &mut params.denoise);
            graph(ui, &self.history, 1, graph_height);
            slider(
                ui,
                "Strength",
                egui::Slider::new(&mut params.attenuation, 0..=FULL_ATTENUATION_DB).suffix(" dB"),
            )
            .on_hover_text("0 dB bypasses noise reduction. 100 dB applies full noise reduction.");
        });
    }

    fn check_updates(&mut self, ctx: &egui::Context) {
        let ctx = ctx.clone();
        self.updates.check(move || ctx.request_repaint());
    }

    fn cancel_update(&mut self) {
        self.updates.cancel_download();
        if let Some(session) = &self.session {
            session.release_idle();
        }
    }

    fn update_app(&mut self, ctx: &egui::Context) {
        let automatic = self.preferences.automatic_update_checks;
        let wake = ctx.clone();
        self.updates.poll(automatic, move || wake.request_repaint());
        if matches!(self.updates.status, Status::Ready { .. })
            && can_install(
                self.mode,
                self.pending_start,
                self.session.as_ref().map(|s| s.state),
            )
            && self.session.as_ref().is_none_or(Session::hold_if_idle)
        {
            if self.updates.install(self.tray.hidden()) {
                self.tray.quit(ctx);
                return;
            }
            if let Some(session) = &self.session {
                session.release_idle();
            }
        }
        if automatic && let Some(delay) = self.updates.time_until_check() {
            if delay.is_zero() {
                self.check_updates(ctx);
            } else {
                ctx.request_repaint_after(delay);
            }
        }
    }

    fn refresh_startup_setting(&mut self) {
        match startup::enabled() {
            Ok(enabled) => {
                self.startup_enabled = Some(enabled);
                self.startup_error = None;
            }
            Err(error) => {
                self.startup_enabled = None;
                self.startup_error = Some(format!("{error:#}"));
            }
        }
    }

    fn app_settings(&mut self, ui: &mut Ui) {
        card().show(ui, |ui| {
            let height = ui.available_height();
            ui.set_min_height(height);
            ui.spacing_mut().item_spacing.y = 0.0;
            let row_gap = ((height - 4.0 * CONTROL_ROW_HEIGHT) / 4.0).max(0.0);
            let update_size = vec2(110.0, CONTROL_ROW_HEIGHT);
            let footer_size = vec2(
                (ui.available_width() - ui.spacing().item_spacing.x) * 0.5,
                CONTROL_ROW_HEIGHT,
            );
            control_row(ui, |ui| {
                let label = "Start with the system";
                ui.label(label);
                if let Some(error) = &self.startup_error {
                    ui.label(RichText::new("Unavailable").color(WARNING).size(12.0))
                        .on_hover_text(error);
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let enabled = self.startup_enabled.unwrap_or(false);
                    if let Some(next) = ui.add_enabled_ui(startup::SUPPORTED && self.startup_enabled.is_some(), |ui| {
                        on_off(ui, label, enabled, "Start NoiseTrim in the system tray when you sign in.")
                    }).inner {
                        match startup::set_enabled(next) {
                            Ok(()) => self.refresh_startup_setting(),
                            Err(error) => self.startup_error = Some(format!("{error:#}")),
                        }
                    }
                });
            });

            let installed = env!("CARGO_PKG_VERSION");
            let updates_supported = !matches!(self.updates.status, Status::Unsupported);
            ui.add_space(row_gap);
            control_row(ui, |ui| {
                let label = "Update automatically";
                ui.label(label).on_hover_text(format!("NoiseTrim {installed} is installed."));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let enabled = self.preferences.automatic_update_checks;
                    if let Some(next) = ui.add_enabled_ui(updates_supported, |ui| {
                        on_off(ui, label, enabled, "Download and verify new releases in the background. Restart only when Off or waiting for a listener.")
                    }).inner {
                        self.preferences.automatic_update_checks = next;
                        if next {
                            self.check_updates(ui.ctx());
                        } else {
                            self.cancel_update();
                        }
                    }
                });
            });
            ui.add_space(row_gap);
            let update_button = control_row(ui, |ui| {
                let button = if matches!(self.updates.status, Status::Available(_)) {
                    let button = ui.add(Button::new(RichText::new("Update now").color(BG).strong()).fill(OUT).min_size(update_size))
                        .on_hover_text("Download and verify the update. Restart when Off or waiting for a listener.");
                    if button.clicked() {
                        let ctx = ui.ctx().clone();
                        self.updates.download(move || ctx.request_repaint());
                    }
                    button
                } else if matches!(self.updates.status, Status::Ready { .. }) {
                    let button = ui.add(Button::new("Cancel").min_size(update_size))
                        .on_hover_text("Discard this download and keep running the current version.");
                    if button.clicked() {
                        self.cancel_update();
                    }
                    button
                } else {
                    let (label, enabled) = match self.updates.status {
                        Status::Downloading(_) => ("Updating…", false),
                        Status::Restarting => ("Restarting…", false),
                        Status::Checking | Status::Unsupported => ("Check now", false),
                        _ => ("Check now", true),
                    };
                    let button = ui.add_enabled(enabled, Button::new(label).min_size(update_size));
                    if button.clicked() {
                        self.check_updates(ui.ctx());
                    }
                    button
                };
                let status = match &self.updates.status {
                    Status::Idle => format!("{installed} is installed"),
                    Status::Checking => "Checking GitHub…".into(),
                    Status::Current => format!("{installed} is the latest version"),
                    Status::Available(update) => format!("{installed} installed · {} available", update.version),
                    Status::Downloading(_) => "Downloading and verifying…".into(),
                    Status::Ready { update, .. } => format!("{} will install when idle", update.version),
                    Status::Restarting => "Installing update…".into(),
                    Status::AccessRequired => "GitHub access required".into(),
                    Status::TryLater => "GitHub is busy. Try again later.".into(),
                    Status::Unavailable => "Couldn’t check for updates".into(),
                    Status::Unsupported => "Updates are available for Linux and Windows x64".into(),
                };
                if let Some(error) = &self.updates.error {
                    ui.add(egui::Label::new(RichText::new("Update failed.").size(12.0).color(WARNING)).truncate())
                        .on_hover_text(error);
                } else if matches!(self.updates.status, Status::AccessRequired) {
                    ui.hyperlink_to(RichText::new(status).size(12.0), releases_url())
                        .on_hover_text("View releases with your GitHub account. Automatic checks of a private repository use NOISETRIM_GITHUB_TOKEN.");
                } else {
                    ui.add(egui::Label::new(RichText::new(status).color(MUTED).size(12.0)).truncate().show_tooltip_when_elided(true));
                }
                button.rect
            });

            ui.add_space(2.0 * row_gap);
            let footer = control_row(ui, |ui| {
                let refresh = ui.add_enabled(self.session.is_none(), Button::new("Refresh devices").min_size(footer_size));
                if refresh.clicked() {
                    self.refresh_devices();
                }
                let reset = ui.add(Button::new("Reset processing").min_size(footer_size));
                if reset.clicked() {
                    self.preferences.params = Params::default();
                }
                refresh.rect.union(reset.rect)
            });
            let divider_y = (update_button.bottom() + footer.top()) * 0.5;
            ui.painter().hline(footer.x_range(), divider_y, Stroke::new(1.0, BORDER));
        });
    }
}

impl eframe::App for NoiseTrim {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.tray.update(ctx);
        if self.tray.quitting()
            || (!self.tray.hidden() && ctx.input(|i| i.viewport().close_requested()))
        {
            return;
        }
        self.update_audio(ctx);
        self.start_pending_session(ctx);
        self.update_app(ctx);
    }

    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        if self.tray.hidden() || self.tray.quitting() {
            return;
        }
        if self.fit_initial_window && ui.input(|input| input.focused) {
            self.fit_initial_window = false;
            // Some window managers enlarge a window when they first map it.
            let size = vec2(WINDOW_WIDTH, WINDOW_HEIGHT);
            if ui.available_width() > size.x || ui.available_height() > size.y {
                ui.ctx()
                    .send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
            }
        }
        let power_on = self.preferences.power_on;
        let automatic = self.preferences.automatic_update_checks;
        let gain_db = self.preferences.params.output_gain_db;
        Frame::new()
            .fill(BG)
            .inner_margin(WINDOW_MARGIN)
            .show(ui, |ui| {
                ui.set_min_size(ui.available_size());
                self.body(ui);
            });
        if (power_on != self.preferences.power_on
            || automatic != self.preferences.automatic_update_checks
            || gain_db != self.preferences.params.output_gain_db)
            && let Some(storage) = frame.storage_mut()
        {
            self.save(storage);
            storage.flush();
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, SETTINGS_KEY, &self.preferences);
    }
}

fn card() -> Frame {
    Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(SURFACE_RADIUS)
        .inner_margin(Margin::symmetric(7, 8))
}

struct SwitchOption<T> {
    value: T,
    label: &'static str,
    fill: Color32,
    available: bool,
    help: &'static str,
}

fn segmented_switch<T: Copy + PartialEq>(
    ui: &mut Ui,
    name: &str,
    current: T,
    options: &[SwitchOption<T>],
    segment: Vec2,
) -> Option<T> {
    let width = options.len() as f32 * segment.x
        + options.len().saturating_sub(1) as f32 * SWITCH_SEGMENT_GAP;
    ui.allocate_ui_with_layout(
        vec2(width + SWITCH_PADDING, segment.y + SWITCH_PADDING),
        Layout::left_to_right(Align::Center),
        |ui| {
            Frame::new()
                .fill(BG)
                .stroke(Stroke::new(f32::from(SWITCH_BORDER), BORDER))
                .corner_radius(SURFACE_RADIUS)
                .inner_margin(SWITCH_MARGIN)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.x = SWITCH_SEGMENT_GAP;
                    ui.spacing_mut().interact_size = segment;
                    ui.spacing_mut().button_padding = vec2(4.0, 3.0);
                    let mut next = None;
                    for option in options {
                        let selected = option.value == current;
                        let text = if !selected {
                            MUTED
                        } else if option.fill == BORDER {
                            TEXT
                        } else {
                            BG
                        };
                        let button = Button::new(
                            RichText::new(option.label).size(12.0).strong().color(text),
                        )
                        .min_size(segment)
                        .corner_radius(SWITCH_SEGMENT_RADIUS)
                        .fill(if selected { option.fill } else { BG })
                        .stroke(Stroke::NONE);
                        let available = ui.is_enabled() && (option.available || selected);
                        let response = ui
                            .add_enabled(available, button)
                            .on_hover_text(option.help)
                            .on_disabled_hover_text(option.help);
                        response.widget_info(|| {
                            WidgetInfo::selected(
                                WidgetType::RadioButton,
                                available,
                                selected,
                                format!("{name} {}", option.label),
                            )
                        });
                        if response.has_focus() || response.hovered() && !selected {
                            ui.painter().rect_stroke(
                                response.rect,
                                SWITCH_SEGMENT_RADIUS,
                                Stroke::new(1.0, IN),
                                StrokeKind::Inside,
                            );
                        }
                        if response.clicked() && !selected {
                            next = Some(option.value);
                        }
                    }
                    next
                })
                .inner
        },
    )
    .inner
}

fn mode_switch(ui: &mut Ui, current: Mode, can_route: bool, can_listen: bool) -> Option<Mode> {
    segmented_switch(
        ui,
        "Microphone",
        current,
        &[
            SwitchOption {
                value: Mode::Off,
                label: "Off",
                fill: BORDER,
                available: true,
                help: "Close microphone and playback streams.",
            },
            SwitchOption {
                value: Mode::On,
                label: "On",
                fill: OUT,
                available: can_route,
                help: "Send cleaned audio to the selected output.",
            },
            SwitchOption {
                value: Mode::Test,
                label: "Test",
                fill: LISTEN_COLOR,
                available: can_listen,
                help: "Play cleaned audio through the default output.",
            },
        ],
        MODE_SEGMENT_SIZE,
    )
}

fn echo_delay_ms(samples: u32) -> String {
    let ms = f64::from(samples) * 1000. / RATE as f64;
    if ms.fract() == 0. {
        format!("{ms:.0} ms")
    } else {
        format!("{ms:.2} ms")
    }
}

fn level_fraction(db: f32) -> f32 {
    ((db - DISPLAY_FLOOR_DB) / -DISPLAY_FLOOR_DB).clamp(0.0, 1.0)
}

fn level_meter(ui: &mut Ui, live: f32, dropouts: Option<Dropouts>, gain_db: &mut i32) {
    control_row(ui, |ui| {
        let label = ui.label(
            RichText::new("Output level")
                .size(STAGE_TITLE_SIZE)
                .strong(),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let button_size = vec2(30.0, CONTROL_ROW_HEIGHT);
            let increase = ui
                .add_enabled(
                    *gain_db < MAX_OUTPUT_GAIN_DB,
                    Button::new("+").min_size(button_size),
                )
                .on_hover_text("Increase output level by 1 dB")
                .clicked();
            editable(ui, |ui| {
                ui.add_sized(
                    vec2(PARAMETER_VALUE_WIDTH, CONTROL_ROW_HEIGHT),
                    egui::DragValue::new(gain_db)
                        .range(MIN_OUTPUT_GAIN_DB..=MAX_OUTPUT_GAIN_DB)
                        .suffix(" dB")
                        .update_while_editing(false),
                )
                .labelled_by(label.id)
                .on_hover_text("Adjust the level after noise reduction. Click to type a value.");
            });
            let decrease = ui
                .add_enabled(
                    *gain_db > MIN_OUTPUT_GAIN_DB,
                    Button::new("−").min_size(button_size),
                )
                .on_hover_text("Decrease output level by 1 dB")
                .clicked();
            let step = i32::from(increase) - i32::from(decrease);
            *gain_db = (*gain_db + step).clamp(MIN_OUTPUT_GAIN_DB, MAX_OUTPUT_GAIN_DB);
        });
    });
    let (row, response) = ui.allocate_exact_size(
        vec2(ui.available_width(), CONTROL_ROW_HEIGHT),
        Sense::hover(),
    );
    let bar = Rect::from_min_size(row.min + vec2(0.0, 4.0), vec2(row.width(), 11.0));
    paint_level_meter(ui, bar, level_fraction(live));
    response.on_hover_ui(|ui| {
        ui.label("Live output level after processing, from −60 to 0 dBFS.");
        if let Some(stats) = dropouts
            && (stats.underruns > 0 || stats.input_samples > 0 || stats.output_samples > 0)
        {
            ui.label(format!(
                "Audio dropouts {}  ·  Dropped samples {}",
                stats.underruns,
                u64::from(stats.input_samples) + u64::from(stats.output_samples),
            ));
        }
    });
}

fn paint_level_meter(ui: &Ui, bar: Rect, level: f32) {
    let painter = ui.painter();
    let segments = 40;
    let width = bar.width() / segments as f32;
    for i in 0..segments {
        let x = bar.left() + width * i as f32;
        let segment = Rect::from_min_size(pos2(x, bar.top()), vec2(width - 2.0, bar.height()));
        let frac = (i + 1) as f32 / segments as f32;
        let color = if level < frac {
            GRID
        } else if frac >= 0.9 {
            WARNING
        } else {
            OUT
        };
        painter.rect_filled(segment, 2, color);
    }
    for (db, label) in DBFS_TICKS {
        let fraction = level_fraction(db);
        let x = bar.left() + fraction * bar.width();
        let align = match fraction {
            0.0 => Align2::LEFT_CENTER,
            1.0 => Align2::RIGHT_CENTER,
            _ => Align2::CENTER_CENTER,
        };
        painter.text(
            pos2(x, bar.bottom() + 8.0),
            align,
            label,
            FontId::monospace(10.0),
            MUTED,
        );
    }
}

fn editable<R>(ui: &mut Ui, contents: impl FnOnce(&mut Ui) -> R) -> R {
    ui.scope(|ui| {
        let visuals = &mut ui.style_mut().visuals;
        visuals.extreme_bg_color = FIELD;
        visuals.widgets.inactive.weak_bg_fill = FIELD;
        for widget in [
            &mut visuals.widgets.hovered,
            &mut visuals.widgets.active,
            &mut visuals.widgets.open,
        ] {
            widget.weak_bg_fill = FIELD_HOVER;
            widget.bg_stroke = Stroke::new(1.0, IN);
        }
        contents(ui)
    })
    .inner
}

fn column_label(ui: &mut Ui, label: RichText, width: f32) -> Response {
    ui.allocate_ui_with_layout(
        vec2(width, ui.spacing().interact_size.y),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.set_min_width(width);
            ui.add(egui::Label::new(label).truncate())
        },
    )
    .inner
}

fn parameter_label(ui: &mut Ui, label: &str) -> Response {
    column_label(
        ui,
        RichText::new(label).size(12.0).color(MUTED),
        PARAMETER_LABEL_WIDTH,
    )
}

fn control_row<R>(ui: &mut Ui, contents: impl FnOnce(&mut Ui) -> R) -> R {
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), CONTROL_ROW_HEIGHT),
        Layout::left_to_right(Align::Center),
        |ui| {
            ui.spacing_mut().interact_size.y = CONTROL_ROW_HEIGHT;
            ui.spacing_mut().button_padding.y = 4.0;
            contents(ui)
        },
    )
    .inner
}

fn parameter_track_width(ui: &Ui) -> f32 {
    (ui.available_width() - PARAMETER_VALUE_WIDTH - ui.spacing().item_spacing.x).max(0.0)
}

fn slider(ui: &mut Ui, label: &str, control: egui::Slider<'_>) -> Response {
    control_row(ui, |ui| {
        let name = parameter_label(ui, label);
        let width = parameter_track_width(ui);
        editable(ui, |ui| {
            ui.spacing_mut().slider_width = width;
            ui.spacing_mut().interact_size.x = PARAMETER_VALUE_WIDTH;
            ui.visuals_mut().widgets.inactive.bg_fill = BORDER;
            ui.add(
                control
                    .trailing_fill(true)
                    .handle_shape(egui::style::HandleShape::Rect { aspect_ratio: 0.9 }),
            )
            .labelled_by(name.id)
        })
    })
}

fn on_off(ui: &mut Ui, label: &str, enabled: bool, help: &'static str) -> Option<bool> {
    segmented_switch(
        ui,
        label,
        enabled,
        &[
            SwitchOption {
                value: false,
                label: "Off",
                fill: BORDER,
                available: true,
                help,
            },
            SwitchOption {
                value: true,
                label: "On",
                fill: OUT,
                available: true,
                help,
            },
        ],
        ON_OFF_SEGMENT_SIZE,
    )
}

fn stage_header(ui: &mut Ui, title: &str, enabled: &mut bool) -> Response {
    ui.allocate_ui_with_layout(
        vec2(ui.available_width(), STAGE_HEADER_HEIGHT),
        Layout::left_to_right(Align::Center),
        |ui| {
            let label = ui.label(RichText::new(title).size(STAGE_TITLE_SIZE).strong());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().interact_size.y = STAGE_HEADER_HEIGHT;
                ui.spacing_mut().button_padding.y = 4.0;
                if let Some(next) = on_off(
                    ui,
                    title,
                    *enabled,
                    "Enable or disable this processing stage.",
                ) {
                    *enabled = next;
                }
            });
            label
        },
    )
    .inner
}

fn graph(ui: &mut Ui, history: &VecDeque<Levels>, stage: usize, height: f32) {
    let (rect, response) =
        ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let plot = Rect::from_min_max(
        pos2(rect.left() + 31.0, rect.top() + 5.0),
        pos2(rect.right() - 4.0, rect.bottom() - 5.0),
    );
    let painter = ui.painter();
    painter.rect_filled(rect, SURFACE_RADIUS, BG);
    for (db, label) in DBFS_TICKS {
        let y = plot.bottom() - level_fraction(db) * plot.height();
        painter.line_segment(
            [pos2(plot.left(), y), pos2(plot.right(), y)],
            Stroke::new(1.0, GRID),
        );
        painter.text(
            pos2(plot.left() - 5.0, y),
            Align2::RIGHT_CENTER,
            label,
            FontId::monospace(9.0),
            MUTED,
        );
    }
    for tick in 0..=6 {
        let x = plot.left() + tick as f32 * plot.width() / 6.0;
        painter.line_segment(
            [pos2(x, plot.top()), pos2(x, plot.bottom())],
            Stroke::new(1.0, GRID),
        );
    }
    let samples = history.len();
    if samples >= 2 {
        let mut input_area = egui::Mesh::default();
        input_area.reserve_vertices(2 * samples);
        input_area.reserve_triangles(2 * (samples - 1));
        let mut output_line = Vec::with_capacity(samples);
        let level_y = |db| plot.bottom() - level_fraction(db) * plot.height();
        for (i, level) in history.iter().enumerate() {
            let fraction = (HISTORY - samples + i) as f32 / (HISTORY - 1) as f32;
            let x = plot.left() + fraction * plot.width();
            let [input_db, output_db] = level.stages[stage];
            input_area.colored_vertex(pos2(x, level_y(input_db)), INPUT_FILL);
            input_area.colored_vertex(pos2(x, plot.bottom()), INPUT_FILL);
            output_line.push(pos2(x, level_y(output_db)));
        }
        // Join each pair of input samples and their baseline vertices with two triangles.
        for segment in 0..(samples - 1) as u32 {
            let top_left = 2 * segment;
            let bottom_left = top_left + 1;
            let top_right = top_left + 2;
            let bottom_right = top_left + 3;
            input_area.add_triangle(top_left, top_right, bottom_left);
            input_area.add_triangle(bottom_left, top_right, bottom_right);
        }
        painter.add(Shape::mesh(input_area));
        painter.add(Shape::line(
            output_line,
            Stroke::new(OUTPUT_LINE_WIDTH, OUT),
        ));
    }
    response.on_hover_text(if stage == 0 {
        "Time-aligned levels before and after echo cancellation over the last six seconds, from −60 to 0 dBFS"
    } else {
        "Stage input and output levels over the last six seconds, from −60 to 0 dBFS"
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speaker_tooltip_distinguishes_one_sample_from_zero() {
        assert_eq!(echo_delay_ms(0), "0 ms");
        assert_eq!(echo_delay_ms(1), "0.02 ms");
        assert_eq!(echo_delay_ms(128), "2.67 ms");
        assert_eq!(echo_delay_ms(2400), "50 ms");
    }

    #[derive(Default)]
    struct TestStorage(Option<String>);

    #[test]
    fn only_a_stopped_or_listener_idle_app_can_restart() {
        assert!(can_install(Mode::Off, false, None));
        assert!(can_install(
            Mode::On,
            false,
            Some(State::WaitingForListener)
        ));
        assert!(!can_install(Mode::Off, true, None));
        assert!(!can_install(
            Mode::On,
            true,
            Some(State::WaitingForListener)
        ));
        assert!(!can_install(Mode::On, false, None));
        assert!(!can_install(Mode::Test, false, None));
        assert!(!can_install(
            Mode::Test,
            false,
            Some(State::WaitingForListener)
        ));
        for state in [
            State::Starting,
            State::Running,
            State::Reconnecting,
            State::Stopping,
            State::Failed,
        ] {
            for mode in [Mode::Off, Mode::On, Mode::Test] {
                assert!(!can_install(mode, false, Some(state)));
            }
        }
    }

    impl eframe::Storage for TestStorage {
        fn get_string(&self, _: &str) -> Option<String> {
            self.0.clone()
        }
        fn set_string(&mut self, _: &str, value: String) {
            self.0 = Some(value);
        }
        fn remove_string(&mut self, _: &str) {
            self.0 = None;
        }
        fn flush(&mut self) {}
    }

    #[test]
    fn fixed_gain_survives_removal_of_the_fit_target() {
        let legacy =
            r#"(input:Some("microphone"),params:(output_gain_db:-7,gain_target_dbfs:-29))"#;
        let mut storage = TestStorage(Some(legacy.into()));
        let preferences: Preferences = eframe::get_value(&storage, SETTINGS_KEY).unwrap();
        assert_eq!(preferences.params.output_gain_db, -7);
        eframe::set_value(&mut storage, SETTINGS_KEY, &preferences);
        assert!(!storage.0.as_ref().unwrap().contains("gain_target_dbfs"));
        let restored: Preferences = eframe::get_value(&storage, SETTINGS_KEY).unwrap();
        assert_eq!(restored.params.output_gain_db, -7);
    }

    #[test]
    fn legacy_preferences_keep_settings_after_removing_noise_modes() {
        let legacy = r#"(params:(input_gain_db:6, output_gain_db:-4.6, attenuation:18.6, gate:true, threshold:0.6, close_frames:6, denoise:false, NOISE_MODE), automatic_update_checks:false, virtual_mic_listener:false, continuous_outputs:["always-on"], listeners:{"playback":"recorder"})"#;
        for field in ["", "noise_mode:Performance", "noise_mode:Quality"] {
            let mut storage = TestStorage(Some(legacy.replace("NOISE_MODE", field)));
            let mut old: Preferences = eframe::get_value(&storage, SETTINGS_KEY).unwrap();
            assert_eq!(old.params.attenuation, 19);
            assert!(!old.params.denoise && !old.params.echo_cancel);
            assert_eq!(old.params.output_gain_db, -5);
            assert!(!old.automatic_update_checks);
            assert_eq!(old.speaker, None);
            assert_eq!(
                old.listeners.get("playback").map(String::as_str),
                Some("recorder")
            );

            assert!(old.listener_for_output("always-on") == Listener::default());
            old.params.echo_cancel = true;
            old.speaker = Some("speakers".into());
            old.params.output_gain_db = 6;
            old.set_listener_for_output(
                "detected-output",
                Listener::Device("detected-recording".into()),
            );
            eframe::set_value(&mut storage, SETTINGS_KEY, &old);
            assert!(!storage.0.as_ref().unwrap().contains("noise_mode"));
            let current: Preferences = eframe::get_value(&storage, SETTINGS_KEY).unwrap();
            assert_eq!(current.params.attenuation, 19);
            assert_eq!(current.speaker.as_deref(), Some("speakers"));
            assert!(current.params.echo_cancel);
            assert_eq!(current.params.output_gain_db, 6);
            assert!(current.listener_for_output("always-on") == Listener::default());
            assert!(current.listener_for_output("new-cable") == Listener::default());
            assert!(matches!(
                current.listener_for_output("detected-output"),
                Listener::Device(id) if id == "detected-recording"
            ));
            assert_eq!(
                current.listeners.get("playback").map(String::as_str),
                Some("recorder")
            );
        }
    }

    #[test]
    fn levels_flatline_at_the_display_floor() {
        assert_eq!(level_fraction(DISPLAY_FLOOR_DB), 0.0);
        assert_eq!(level_fraction(-61.0), 0.0);
        assert_eq!(level_fraction(FLOOR_DB), 0.0);
        assert_eq!(level_fraction(-30.0), 0.5);
        assert_eq!(level_fraction(-15.0), 0.75);
        assert_eq!(level_fraction(0.0), 1.0);
        assert_eq!(level_fraction(6.0), 1.0);
    }
}
