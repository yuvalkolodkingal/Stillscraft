//! Zoomable image view shared by the loupe, survey and develop canvases.

use egui::{Color32, Pos2, Rect, Response, Sense, TextureHandle, Ui, Vec2, pos2, vec2};

/// Fit-to-view or a fixed scale around a centre point (in normalised image coordinates).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zoom {
    pub fit: bool,
    /// Physical screen pixels per image pixel (1.0 = 100 %).
    pub scale: f32,
    pub center: Vec2,
}

impl Default for Zoom {
    fn default() -> Self {
        Zoom { fit: true, scale: 1.0, center: vec2(0.5, 0.5) }
    }
}

pub fn fit_rect(size: Vec2, view: Rect) -> Rect {
    if size.x <= 0.0 || size.y <= 0.0 {
        return view;
    }
    let s = (view.width() / size.x).min(view.height() / size.y);
    Rect::from_center_size(view.center(), size * s)
}

impl Zoom {
    /// Where an image of `size` (pixels, at full resolution) is drawn in `view`.
    pub fn image_rect(&self, size: Vec2, view: Rect, ppp: f32) -> Rect {
        if self.fit {
            return fit_rect(size, view);
        }
        let disp = size * self.scale / ppp;
        let min = view.center() - vec2(self.center.x * disp.x, self.center.y * disp.y);
        Rect::from_min_size(min, disp)
    }

    /// Toggle between fit and 100 % around `at` (a screen point inside the image), Lightroom's Z.
    pub fn toggle(&mut self, size: Vec2, view: Rect, ppp: f32, at: Option<Pos2>) {
        let r = self.image_rect(size, view, ppp);
        if self.fit {
            let p = at.filter(|p| r.contains(*p)).unwrap_or(r.center());
            self.center = vec2((p.x - r.min.x) / r.width(), (p.y - r.min.y) / r.height());
            self.scale = 1.0;
            self.fit = false;
        } else {
            self.fit = true;
        }
    }

    pub fn fit_scale(size: Vec2, view: Rect, ppp: f32) -> f32 {
        fit_rect(size, view).width() * ppp / size.x.max(1.0)
    }

    /// Wheel zoom around the pointer and drag to pan. Returns true when anything changed.
    pub fn handle(&mut self, ui: &Ui, resp: &Response, size: Vec2, view: Rect, pan_with_drag: bool) -> bool {
        let ppp = ui.ctx().pixels_per_point();
        let mut changed = false;
        if resp.hovered() {
            let (scroll, ctrl) = ui.input(|i| (i.smooth_scroll_delta.y + i.zoom_delta().ln() * 200.0, i.modifiers.command));
            let _ = ctrl;
            if scroll.abs() > 0.1 {
                let r = self.image_rect(size, view, ppp);
                let p = resp.hover_pos().unwrap_or(view.center());
                let fit = Zoom::fit_scale(size, view, ppp);
                let cur = if self.fit { fit } else { self.scale };
                let new = (cur * (scroll / 300.0).exp()).clamp(fit.min(0.05), 8.0);
                // keep the image point under the pointer fixed
                let u = vec2((p.x - r.min.x) / r.width(), (p.y - r.min.y) / r.height());
                let disp = size * new / ppp;
                let min = p - vec2(u.x * disp.x, u.y * disp.y);
                self.center = vec2((view.center().x - min.x) / disp.x, (view.center().y - min.y) / disp.y);
                self.scale = new;
                self.fit = new <= fit * 1.001;
                changed = true;
            }
        }
        if pan_with_drag && !self.fit && resp.dragged() {
            let d = resp.drag_delta();
            let disp = size * self.scale / ppp;
            self.center -= vec2(d.x / disp.x, d.y / disp.y);
            changed = true;
        }
        if !self.fit {
            self.center = self.center.clamp(vec2(0.0, 0.0), vec2(1.0, 1.0));
        }
        changed
    }
}

/// Paint a texture into `rect`, clipped to `clip`.
pub fn paint_image(ui: &Ui, tex: &TextureHandle, rect: Rect, clip: Rect) {
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    ui.painter().with_clip_rect(clip).image(tex.id(), rect, uv, Color32::WHITE);
}

/// Allocate the whole available area as an interactive canvas.
pub fn canvas(ui: &mut Ui) -> (Rect, Response) {
    let rect = ui.available_rect_before_wrap();
    let resp = ui.allocate_rect(rect, Sense::click_and_drag());
    (rect, resp)
}

/// Screen point -> normalised image coordinates.
pub fn to_norm(p: Pos2, img: Rect) -> [f32; 2] {
    [(p.x - img.min.x) / img.width(), (p.y - img.min.y) / img.height()]
}

/// Normalised image coordinates -> screen point.
pub fn to_screen(n: [f32; 2], img: Rect) -> Pos2 {
    pos2(img.min.x + n[0] * img.width(), img.min.y + n[1] * img.height())
}
