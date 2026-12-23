use std::sync::mpsc::{self, Receiver, Sender};

use eframe::egui::{self, ViewportCommand};

use crate::reopen::Reopen;

enum Action {
    Open,
    Close,
}

#[derive(Clone)]
struct Events {
    sender: Sender<Action>,
    ctx: egui::Context,
}

impl Events {
    fn send(&self, action: Action) {
        if self.sender.send(action).is_ok() {
            self.ctx.request_repaint();
        }
    }
}

pub struct Tray {
    native: Option<platform::Handle>,
    _reopen: Option<Reopen>,
    actions: Receiver<Action>,
    hidden: bool,
    quitting: bool,
}

impl Tray {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        icon: &egui::IconData,
        start_in_tray: bool,
        mut reopen: Option<Reopen>,
    ) -> Self {
        let (sender, actions) = mpsc::channel();
        let events = Events {
            sender,
            ctx: cc.egui_ctx.clone(),
        };
        if let Some(reopen) = &mut reopen {
            let activation = events.clone();
            if let Err(error) = reopen.listen(move || activation.send(Action::Open)) {
                eprintln!("Listen for window activation: {error}");
            }
        }
        let mut tray = Self {
            native: platform::Handle::new(cc, icon, events),
            _reopen: reopen,
            actions,
            hidden: false,
            quitting: false,
        };
        if start_in_tray && tray.available() {
            tray.hide(&cc.egui_ctx);
        }
        tray
    }

    pub fn hidden(&self) -> bool {
        self.hidden
    }

    pub fn quitting(&self) -> bool {
        self.quitting
    }

    pub fn quit(&mut self, ctx: &egui::Context) {
        if !self.quitting {
            self.quitting = true;
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
    }

    fn available(&self) -> bool {
        self.native
            .as_ref()
            .is_some_and(platform::Handle::available)
    }

    fn hide(&mut self, ctx: &egui::Context) {
        ctx.send_viewport_cmd(ViewportCommand::Visible(false));
        self.hidden = true;
    }

    pub fn update(&mut self, ctx: &egui::Context) {
        if self.quitting {
            return;
        }
        let mut open = false;
        for action in self.actions.try_iter() {
            match action {
                Action::Open => open = true,
                Action::Close => {
                    self.quit(ctx);
                    return;
                }
            }
        }

        let available = self.available();
        if open || (self.hidden && !available) {
            ctx.send_viewport_cmd(ViewportCommand::Visible(true));
            ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(ViewportCommand::Focus);
            self.hidden = false;
        } else if available && !self.hidden && ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.hide(ctx);
        }
    }
}

#[cfg(target_os = "linux")]
pub fn enable_window_hiding(builder: &mut winit::event_loop::EventLoopBuilder<eframe::UserEvent>) {
    use winit::platform::x11::EventLoopBuilderExtX11;

    // Winit cannot hide a native Wayland window. Use XWayland if it is reachable.
    if (std::env::var_os("WAYLAND_DISPLAY").is_some()
        || std::env::var_os("WAYLAND_SOCKET").is_some())
        && std::env::var_os("DISPLAY").is_some()
        && x11rb::connect(None).is_ok()
    {
        builder.with_x11();
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use ksni::{blocking::TrayMethods, menu::StandardItem};
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    use super::{Action, Events, egui};
    use crate::{APP_ID, APP_NAME};

    pub struct Handle {
        tray: ksni::blocking::Handle<Item>,
        available: Arc<AtomicBool>,
    }

    impl Handle {
        pub fn new(
            cc: &eframe::CreationContext<'_>,
            icon: &egui::IconData,
            events: Events,
        ) -> Option<Self> {
            if !matches!(
                cc.window_handle().ok()?.as_raw(),
                RawWindowHandle::Xlib(_) | RawWindowHandle::Xcb(_)
            ) {
                return None;
            }
            let available = Arc::new(AtomicBool::new(true));
            let tray = Item {
                icon: ksni::Icon {
                    width: icon.width as i32,
                    height: icon.height as i32,
                    data: icon
                        .rgba
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|rgba| [rgba[3], rgba[0], rgba[1], rgba[2]])
                        .collect(),
                },
                events,
                available: Arc::clone(&available),
            }
            .spawn()
            .ok()?;
            Some(Self { tray, available })
        }

        pub fn available(&self) -> bool {
            self.available.load(Ordering::Relaxed) && !self.tray.is_closed()
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            self.tray.shutdown();
        }
    }

    struct Item {
        icon: ksni::Icon,
        events: Events,
        available: Arc<AtomicBool>,
    }

    impl ksni::Tray for Item {
        const MENU_ON_ACTIVATE: bool = true;

        fn id(&self) -> String {
            APP_ID.into()
        }

        fn title(&self) -> String {
            APP_NAME.into()
        }

        fn icon_pixmap(&self) -> Vec<ksni::Icon> {
            vec![self.icon.clone()]
        }

        fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
            vec![
                StandardItem {
                    label: "Open".into(),
                    activate: Box::new(|item: &mut Self| item.events.send(Action::Open)),
                    ..Default::default()
                }
                .into(),
                StandardItem {
                    label: "Close".into(),
                    activate: Box::new(|item: &mut Self| item.events.send(Action::Close)),
                    ..Default::default()
                }
                .into(),
            ]
        }

        fn watcher_offline(&self, _reason: ksni::OfflineReason) -> bool {
            self.available.store(false, Ordering::Relaxed);
            self.events.ctx.request_repaint();
            true
        }

        fn watcher_online(&self) {
            self.available.store(true, Ordering::Relaxed);
            self.events.ctx.request_repaint();
        }
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use std::sync::Arc;

    use tray_icon::{
        Icon, TrayIcon, TrayIconBuilder,
        menu::{Menu, MenuEvent, MenuItem},
    };

    use super::{Action, Events, egui};
    use crate::APP_NAME;

    pub struct Handle {
        _icon: TrayIcon,
    }

    impl Handle {
        pub fn new(
            _cc: &eframe::CreationContext<'_>,
            icon: &egui::IconData,
            events: Events,
        ) -> Option<Self> {
            let menu = Menu::new();
            let open = MenuItem::new("Open", true, None);
            let close = MenuItem::new("Close", true, None);
            menu.append_items(&[&open, &close]).ok()?;
            let icon = TrayIconBuilder::new()
                .with_icon(Icon::from_rgba(icon.rgba.clone(), icon.width, icon.height).ok()?)
                .with_tooltip(APP_NAME)
                .with_menu(Box::new(menu))
                .with_menu_on_left_click(true)
                .build()
                .ok()?;
            let open = open.id().clone();
            let close = close.id().clone();
            MenuEvent::set_event_handler(Some(Arc::new(move |event| {
                if event.id == open {
                    events.send(Action::Open);
                } else if event.id == close {
                    events.send(Action::Close);
                }
            })));
            Some(Self { _icon: icon })
        }

        pub fn available(&self) -> bool {
            true
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            MenuEvent::set_event_handler(None);
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod platform {
    use super::{Events, egui};

    pub struct Handle;

    impl Handle {
        pub fn new(
            _cc: &eframe::CreationContext<'_>,
            _icon: &egui::IconData,
            _events: Events,
        ) -> Option<Self> {
            None
        }

        pub fn available(&self) -> bool {
            false
        }
    }
}
