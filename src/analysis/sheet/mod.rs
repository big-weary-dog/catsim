//! Per-move sheets: frames and charts of a telemetry run against the reference, one PNG per scene that a
//! reviewer can read on a phone (`docs/reference/catsim-feel-audit.md` §5).
//!
//! On a `--telemetry` capture run, when a scene ends, `SheetPlugin` writes `<out>/<scene>-analysis.png`
//! (`draw::WIDTH` wide): the scene's saved frames (up to `draw::MAX_FRAMES`, large), the charts `charts`
//! picks for it, and `metrics::score`'s table with failures in red; and the same metrics as JSON in
//! `<out>/<scene>-analysis.json`. Capture saves the last frame a few
//! frames after `SceneEnded`, so the sheet waits in `Last` until every frame the scene saves is on disk
//! and newer than the scene's start (at most `MAX_WAIT_FRAMES`, then it draws without the missing ones).
//! Only the lab scenes (`telemetry::scenes`) have known frames; other scenes get charts only.
//!
//! Any capture run of `cat-gallery` also writes `<out>/cat-proportions.png`, the proportions page
//! (`proportions`), with the gallery's side view on it, and `<out>/cat-turntable.png` (`turntable`).
//!
//! - `clips`: a recording's clips (`physcat::clips` picks them): stick-figure frames over the footfall
//!   strip, and the `<scene>-clips.png` page.
//! - `charts`: what each chart shows, as data.
//! - `draw`: the layout and the drawing, with `plotters` into a pixel buffer.
//! - `proportions`: the proportions page, drawn from the rest skeleton and skin.
//! - `skin`: a scene's skin page (`<scene>-skin.png`, written beside its sheet): what the pose does to
//!   the skin, from the telemetry alone.
//! - `turntable`: the gallery's turntable before and after (`<out>/before`, if it exists) and the
//!   silhouette panel, as `cat-turntable.png`.

mod charts;
pub mod clips;
mod draw;
mod proportions;
mod skin;
mod turntable;

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use bevy::asset::RenderAssetUsages;
use bevy::image::{CompressedImageFormats, ImageSampler, ImageType};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

use crate::analysis::metrics;
use crate::capture::{CaptureArgs, SceneEnded, SceneStarted};
use crate::telemetry::record::Telemetry;
use crate::telemetry::scenes::lab_scenes;
use crate::telemetry::{Recorder, TelemetrySet};

/// Frames a finished scene waits for its saved frames before drawing without them.
const MAX_WAIT_FRAMES: u32 = 600;

pub struct SheetPlugin;

impl Plugin for SheetPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PendingSheets>()
            .add_systems(
                Last,
                (queue_sheets, write_sheets)
                    .chain()
                    .after(TelemetrySet::Write)
                    .run_if(telemetry_run),
            )
            .add_systems(
                Last,
                (write_proportions, write_turntable).run_if(resource_exists::<CaptureArgs>),
            );
    }
}

/// The scene whose end writes the proportions page, and its side view on it.
const GALLERY: &str = "cat-gallery";
const GALLERY_SIDE: &str = "cat-gallery-turn-090.png";

/// Writes the proportions page when the gallery ends; its side view was saved well before the end.
fn write_proportions(
    mut ended: MessageReader<SceneEnded>,
    args: Res<CaptureArgs>,
    mut exit: MessageWriter<AppExit>,
) {
    if !ended.read().any(|scene| scene.name == GALLERY) {
        return;
    }
    let path = args.out.join("cat-proportions.png");
    let photo = args.out.join(GALLERY_SIDE);
    match proportions::write(&path, photo.exists().then_some(photo.as_path())) {
        Ok(()) => info!("saved {}", path.display()),
        Err(err) => {
            error!("cannot save {}: {err}", path.display());
            exit.write(AppExit::error());
        }
    }
}

/// The gallery's last view, saved a few frames after the scene ends.
const GALLERY_LAST: &str = "cat-gallery-top.png";

/// Writes the turntable page once the gallery has ended and its last view is on disk and newer than the
/// end (at most `MAX_WAIT_FRAMES` later, then the page fails).
fn write_turntable(
    mut ended: MessageReader<SceneEnded>,
    args: Res<CaptureArgs>,
    mut exit: MessageWriter<AppExit>,
    mut waiting: Local<Option<(SystemTime, u32)>>,
) {
    if ended.read().any(|scene| scene.name == GALLERY) {
        *waiting = Some((SystemTime::now(), 0));
    }
    let Some((since, waited)) = *waiting else {
        return;
    };
    let last = args.out.join(GALLERY_LAST);
    let fresh = std::fs::metadata(&last)
        .and_then(|m| m.modified())
        .is_ok_and(|at| at >= since);
    if !fresh && waited < MAX_WAIT_FRAMES {
        *waiting = Some((since, waited + 1));
        return;
    }
    *waiting = None;
    let path = args.out.join("cat-turntable.png");
    let before = args.out.join("before");
    match turntable::write(
        &path,
        &args.out,
        before.is_dir().then_some(before.as_path()),
    ) {
        Ok(()) => info!("saved {}", path.display()),
        Err(err) => {
            error!("cannot save {}: {err}", path.display());
            exit.write(AppExit::error());
        }
    }
}

fn telemetry_run(args: Option<Res<CaptureArgs>>) -> bool {
    args.is_some_and(|args| args.telemetry)
}

/// A scene's sheet, waiting for its frames.
struct Pending {
    telemetry: Telemetry,
    /// Wall time the scene started: older frame files are from an earlier run.
    started: SystemTime,
    waited: u32,
}

#[derive(Resource, Default)]
struct PendingSheets {
    started: Vec<(String, SystemTime)>,
    pending: Vec<Pending>,
}

fn queue_sheets(
    mut started: MessageReader<SceneStarted>,
    mut ended: MessageReader<SceneEnded>,
    recorder: Res<Recorder>,
    mut sheets: ResMut<PendingSheets>,
) {
    for scene in started.read() {
        sheets.started.push((scene.name.clone(), SystemTime::now()));
    }
    for scene in ended.read() {
        let Some(telemetry) = recorder.finished.as_ref().filter(|t| t.scene == scene.name) else {
            continue;
        };
        let started = sheets
            .started
            .iter()
            .rev()
            .find(|(name, _)| *name == scene.name)
            .map_or(SystemTime::UNIX_EPOCH, |(_, at)| *at);
        sheets.pending.push(Pending {
            telemetry: telemetry.clone(),
            started,
            waited: 0,
        });
    }
}

fn write_sheets(
    mut sheets: ResMut<PendingSheets>,
    args: Res<CaptureArgs>,
    mut exit: MessageWriter<AppExit>,
) {
    let mut waiting = Vec::new();
    for mut sheet in std::mem::take(&mut sheets.pending) {
        let shots = shots(&args.out, &sheet.telemetry.scene);
        let fresh = |path: &Path| {
            std::fs::metadata(path)
                .and_then(|m| m.modified())
                .is_ok_and(|at| at >= sheet.started)
        };
        let ready = shots.iter().all(|(path, _)| fresh(path));
        if !ready && sheet.waited < MAX_WAIT_FRAMES {
            sheet.waited += 1;
            waiting.push(sheet);
            continue;
        }
        let frames: Vec<(PathBuf, String)> =
            shots.into_iter().filter(|(path, _)| fresh(path)).collect();
        let path = args
            .out
            .join(format!("{}-analysis.png", sheet.telemetry.scene));
        match write_sheet(&path, &sheet.telemetry, &frames) {
            Ok(()) => info!("saved {}", path.display()),
            Err(err) => {
                error!("cannot save {}: {err}", path.display());
                exit.write(AppExit::error());
            }
        }
    }
    sheets.pending = waiting;
}

/// The frames a lab scene saves, in time order: path and label.
fn shots(out: &Path, scene: &str) -> Vec<(PathBuf, String)> {
    let Some(scene) = lab_scenes().into_iter().find(|s| s.name == scene) else {
        return Vec::new();
    };
    let mut snaps = scene.snaps.clone();
    snaps.sort_by(f32::total_cmp);
    let mut shots: Vec<(f32, String, String)> = snaps
        .iter()
        .enumerate()
        .map(|(i, at)| (*at, format!("{}-{i:02}", scene.name), String::new()))
        .collect();
    shots.extend(
        scene
            .views
            .iter()
            .map(|v| (v.at, format!("{}-{}", scene.name, v.name), v.name.clone())),
    );
    shots.sort_by(|a, b| a.0.total_cmp(&b.0));
    shots
        .into_iter()
        .take(draw::MAX_FRAMES)
        .map(|(at, stem, name)| {
            let label = if name.is_empty() {
                format!("{at:.2} s")
            } else {
                format!("{name} · {at:.2} s")
            };
            (out.join(format!("{stem}.png")), label)
        })
        .collect()
}

/// Draws and saves the sheet of `telemetry` with the frames at `frames` (path, label), and its metrics
/// beside it as JSON.
fn write_sheet(
    path: &Path,
    telemetry: &Telemetry,
    frames: &[(PathBuf, String)],
) -> Result<(), String> {
    let scored = metrics::score(&telemetry.scene, telemetry);
    let table = path.with_extension("json");
    let text = serde_json::to_string_pretty(&scored).map_err(|e| e.to_string())?;
    std::fs::write(&table, text).map_err(|e| format!("{}: {e}", table.display()))?;
    let charts = charts::charts(&telemetry.scene, telemetry, &scored);
    let size = frames
        .first()
        .map(|(p, _)| read_png(p))
        .transpose()?
        .map_or((16, 9), |i| (i.width(), i.height()));
    let layout = draw::Layout::new(frames.len(), size, charts.len(), scored.len());
    let frames = frames
        .iter()
        .zip(&layout.frames)
        .map(|((path, label), rect)| load_frame(path, rect.w, rect.h, label))
        .collect::<Result<Vec<_>, String>>()?;
    let sheet = draw::Sheet {
        title: format!(
            "{} · {} course · render {:.0} Hz, physics {:.0} Hz",
            telemetry.scene, telemetry.course, telemetry.render_hz, telemetry.fixed_hz
        ),
        frames: &frames,
        charts: &charts,
        metrics: &scored,
    };
    let rgb = draw::draw(&sheet, &layout)?;
    save_rgb(path, layout.width, layout.height, rgb)?;
    let skin = path.with_file_name(format!("{}-skin.png", telemetry.scene));
    skin::write(&skin, telemetry)
}

/// The PNG at `path` scaled to `w` × `h`, for a sheet.
fn load_frame(path: &Path, w: u32, h: u32, label: &str) -> Result<draw::Frame, String> {
    let image = read_png(path)?
        .try_into_dynamic()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .thumbnail_exact(w, h)
        .to_rgb8();
    Ok(draw::Frame {
        width: image.width(),
        height: image.height(),
        rgb: image.into_raw(),
        label: label.to_string(),
    })
}

/// Saves an RGB8 buffer `width` × `height` as a PNG.
fn save_rgb(path: &Path, width: u32, height: u32, rgb: Vec<u8>) -> Result<(), String> {
    let rgba: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|[r, g, b]| [*r, *g, *b, 255])
        .collect();
    Image::new(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
    .try_into_dynamic()
    .map_err(|e| e.to_string())?
    .to_rgb8()
    .save(path)
    .map_err(|e| e.to_string())
}

fn read_png(path: &Path) -> Result<Image, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Image::from_buffer(
        &bytes,
        ImageType::Extension("png"),
        CompressedImageFormats::NONE,
        true,
        ImageSampler::Default,
        RenderAssetUsages::default(),
    )
    .map_err(|e| format!("{}: {e}", path.display()))
}
