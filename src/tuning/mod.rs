//! Tuning values in `assets/tuning/<name>.ron`, one file per area (see `docs/design/parkour-controls.md`).
//! Each area keeps its knobs in one resource and registers it with `register_tuning`, which loads the file
//! at start (falling back to `Default`) and remembers the name so `save_tuning` can write it back.

mod panel;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use bevy::asset::io::file::FileAssetReader;
use bevy::prelude::*;
use bevy::reflect::GetTypeRegistration;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// Bounds every tuning resource meets.
pub trait Tuning:
    Resource + Reflect + GetTypeRegistration + Serialize + DeserializeOwned + Default
{
}

impl<T> Tuning for T where
    T: Resource + Reflect + GetTypeRegistration + Serialize + DeserializeOwned + Default
{
}

/// The file name (without `.ron`) a tuning resource `T` was registered under.
#[derive(Resource, Debug)]
pub struct TuningName<T> {
    pub name: &'static str,
    marker: PhantomData<fn() -> T>,
}

pub struct TuningPlugin;

impl Plugin for TuningPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(panel::TuningPanelPlugin);
    }
}

/// Loads `assets/tuning/<name>.ron` into resource `T` (or `T::default()` if the file is missing or
/// unreadable) and registers `T` for reflection, so the tuning panel can edit it.
#[allow(dead_code, reason = "called by the tasks that add tuning")]
pub fn register_tuning<T: Tuning>(app: &mut App, name: &'static str) {
    let value = load_or_default::<T>(&tuning_dir(), name);
    app.register_type::<T>()
        .insert_resource(value)
        .insert_resource(TuningName::<T> {
            name,
            marker: PhantomData,
        });
}

/// Writes resource `T` back to the file it was registered from.
#[allow(dead_code, reason = "called by the tuning panel")]
pub fn save_tuning<T: Tuning>(world: &World) -> Result<PathBuf, BevyError> {
    let name = world.resource::<TuningName<T>>().name;
    save(&tuning_dir(), name, world.resource::<T>())
}

/// Where tuning files live: `assets/tuning` under Bevy's asset root.
fn tuning_dir() -> PathBuf {
    FileAssetReader::get_base_path()
        .join("assets")
        .join("tuning")
}

fn path(dir: &Path, name: &str) -> PathBuf {
    dir.join(name).with_extension("ron")
}

fn load_or_default<T: Tuning>(dir: &Path, name: &str) -> T {
    let path = path(dir, name);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            info!("tuning: {} not found, using defaults", path.display());
            return T::default();
        }
        Err(err) => {
            warn!(
                "tuning: can't read {}: {err}; using defaults",
                path.display()
            );
            return T::default();
        }
    };
    ron::from_str(&text).unwrap_or_else(|err| {
        warn!(
            "tuning: can't parse {}: {err}; using defaults",
            path.display()
        );
        T::default()
    })
}

fn save<T: Serialize>(dir: &Path, name: &str, value: &T) -> Result<PathBuf, BevyError> {
    let text = ron::ser::to_string_pretty(value, ron::ser::PrettyConfig::default())?;
    std::fs::create_dir_all(dir)?;
    let path = path(dir, name);
    std::fs::write(&path, text + "\n")?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    #[derive(Resource, Reflect, Serialize, Deserialize, Debug, Clone, PartialEq)]
    #[serde(default)]
    struct TestTuning {
        speed_mps: f32,
        turn_rate_degps: f32,
        enabled: bool,
    }

    impl Default for TestTuning {
        fn default() -> Self {
            Self {
                speed_mps: 1.0,
                turn_rate_degps: 90.0,
                enabled: true,
            }
        }
    }

    fn scratch_dir(test: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("catsim-tuning-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn round_trips_through_ron() {
        let dir = scratch_dir("round-trip");
        let tuned = TestTuning {
            speed_mps: 4.25,
            turn_rate_degps: 270.0,
            enabled: false,
        };
        let path = save(&dir, "test", &tuned).unwrap();
        assert_eq!(path, dir.join("test.ron"));
        assert_eq!(load_or_default::<TestTuning>(&dir, "test"), tuned);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_or_broken_file_gives_default() {
        let dir = scratch_dir("fallback");
        assert_eq!(
            load_or_default::<TestTuning>(&dir, "test"),
            TestTuning::default()
        );
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("test.ron"), "(speed_mps: oops").unwrap();
        assert_eq!(
            load_or_default::<TestTuning>(&dir, "test"),
            TestTuning::default()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_fields_keep_defaults() {
        let dir = scratch_dir("partial");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("test.ron"), "(speed_mps: 3.0)").unwrap();
        let loaded = load_or_default::<TestTuning>(&dir, "test");
        assert_eq!(loaded.speed_mps, 3.0);
        assert_eq!(loaded.turn_rate_degps, 90.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
