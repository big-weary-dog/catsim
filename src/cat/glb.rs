//! The Blender-built cat body: `assets/cat/cat.glb`, read into `CatMeshData` for the same CPU
//! dual-quaternion skinning as the lofted body (`mesh::build`).
//!
//! `tools/blender/cat_body.py` builds the glb from `assets/cat/skeleton.json`, the rest skeleton that the
//! `skeleton_json_is_current` test writes from `BONES` (`tools/blender/build.sh` runs both). The glb's
//! vertices are in the `Cat` root's space at the rest pose, and its joints are bones named as in `BONES`,
//! so the loader only maps each joint to its `BONES` index; the bind transforms stay `rest_root_space`.
//!
//! The lofted body stays the default; `CATSIM_BODY=glb` spawns this one instead (`mesh::spawn_mesh`).

use bevy::gltf::gltf::{self, Gltf};

use super::mesh::CatMeshData;
use super::skeleton::BONES;

/// The baked body, compiled in so loading it is synchronous like the loft.
const GLB: &[u8] = include_bytes!("../../assets/cat/cat.glb");

/// The environment variable that picks the body, and the value that picks this one.
pub const BODY_VAR: &str = "CATSIM_BODY";
pub const BODY_GLB: &str = "glb";

/// Whether this run spawns the glb body instead of the loft.
pub fn enabled() -> bool {
    std::env::var(BODY_VAR).is_ok_and(|v| v == BODY_GLB)
}

/// Fur colour where the glb has no vertex colours: the loft's ginger, linear.
const FALLBACK_COLOR: [f32; 4] = [0.776, 0.205, 0.0194, 1.0];

/// Reads the baked body into unindexed triangles with each joint in `BONES` order.
pub fn build() -> CatMeshData {
    from_bytes(GLB).unwrap_or_else(|e| panic!("assets/cat/cat.glb: {e}"))
}

fn from_bytes(bytes: &[u8]) -> Result<CatMeshData, String> {
    let gltf = Gltf::from_slice(bytes).map_err(|e| e.to_string())?;
    let blob = gltf.blob.as_deref();
    let node = gltf
        .document
        .nodes()
        .find(|n| n.mesh().is_some() && n.skin().is_some())
        .ok_or("no skinned mesh")?;
    let skin = node.skin().expect("checked above");
    let to_bone: Vec<u16> = skin
        .joints()
        .map(|j| {
            let name = j.name().unwrap_or_default();
            BONES
                .iter()
                .position(|b| b.name == name)
                .map(|i| i as u16)
                .ok_or_else(|| format!("joint `{name}` is not a bone"))
        })
        .collect::<Result<_, _>>()?;
    let mut out = CatMeshData::default();
    for primitive in node.mesh().expect("checked above").primitives() {
        if primitive.mode() != gltf::mesh::Mode::Triangles {
            return Err("a primitive is not a triangle list".into());
        }
        let reader = primitive.reader(|b| match b.source() {
            gltf::buffer::Source::Bin => blob,
            gltf::buffer::Source::Uri(_) => None,
        });
        let positions: Vec<[f32; 3]> = reader.read_positions().ok_or("no positions")?.collect();
        let normals: Vec<[f32; 3]> = reader.read_normals().ok_or("no normals")?.collect();
        let colors: Vec<[f32; 4]> = reader.read_colors(0).map_or_else(
            || vec![FALLBACK_COLOR; positions.len()],
            |c| c.into_rgba_f32().collect(),
        );
        let joints: Vec<[u16; 4]> = reader
            .read_joints(0)
            .ok_or("no joints")?
            .into_u16()
            .collect();
        let weights: Vec<[f32; 4]> = reader
            .read_weights(0)
            .ok_or("no weights")?
            .into_f32()
            .collect();
        let indices: Vec<u32> = match reader.read_indices() {
            Some(i) => i.into_u32().collect(),
            None => (0..positions.len() as u32).collect(),
        };
        for i in indices {
            let i = i as usize;
            let mut j = [0u16; 4];
            let mut w = weights[i];
            for k in 0..4 {
                if w[k] > 0.0 {
                    j[k] = to_bone[joints[i][k] as usize];
                } else {
                    w[k] = 0.0;
                }
            }
            let sum: f32 = w.iter().sum();
            if sum <= 0.0 {
                return Err(format!("vertex {i} has no weight"));
            }
            out.positions.push(positions[i]);
            out.normals.push(normals[i]);
            out.colors.push(colors[i]);
            out.joints.push(j);
            out.weights.push(w.map(|x| x / sum));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Instant;

    use bevy::math::Mat4;

    use super::*;
    use crate::analysis::shape::{Skin, measure};
    use crate::cat::skeleton::rest_root_space;
    use crate::reference::CatReference;

    const SKELETON_JSON: &str = "assets/cat/skeleton.json";

    /// The rest skeleton as `tools/blender/cat_body.py` reads it: each bone in `BONES` order with its
    /// parent, its joint and its rest rotation (x, y, z, w) in the `Cat` root's space (+Y up, facing -Z).
    fn skeleton_json() -> String {
        let rest = rest_root_space();
        let bones: Vec<serde_json::Value> = BONES
            .iter()
            .map(|b| {
                let t = rest[b.name];
                let round = |v: f32| (f64::from(v) * 1e6).round() / 1e6;
                serde_json::json!({
                    "name": b.name,
                    "parent": b.parent,
                    "joint": t.translation.to_array().map(round),
                    "rotation": t.rotation.to_array().map(round),
                })
            })
            .collect();
        let doc = serde_json::json!({
            "space": "Cat root: metres, +Y up, the cat faces -Z, its left is -X",
            "bones": bones,
        });
        serde_json::to_string_pretty(&doc).expect("json") + "\n"
    }

    /// The committed skeleton matches `BONES`; `CATSIM_WRITE_SKELETON=1` rewrites it.
    #[test]
    fn skeleton_json_is_current() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(SKELETON_JSON);
        let want = skeleton_json();
        if std::env::var_os("CATSIM_WRITE_SKELETON").is_some() {
            std::fs::write(&path, &want).expect("write skeleton.json");
        }
        let have = std::fs::read_to_string(&path).unwrap_or_default();
        assert!(
            have == want,
            "{SKELETON_JSON} is stale: run tools/blender/build.sh to rewrite it and rebuild the glb"
        );
    }

    /// The glb was built from this skeleton: its bind pose puts every joint where `BONES` does.
    #[test]
    fn glb_bind_pose_matches_the_skeleton() {
        let gltf = Gltf::from_slice(GLB).unwrap();
        let blob = gltf.blob.as_deref();
        let node = gltf.document.nodes().find(|n| n.skin().is_some()).unwrap();
        let skin = node.skin().unwrap();
        let inverse: Vec<[[f32; 4]; 4]> = skin
            .reader(|_| blob)
            .read_inverse_bind_matrices()
            .unwrap()
            .collect();
        let rest = rest_root_space();
        let mut named = 0;
        for (joint, m) in skin.joints().zip(inverse) {
            let name = joint.name().unwrap();
            let at = Mat4::from_cols_array_2d(&m).inverse().w_axis.truncate();
            let want = rest[name].translation;
            assert!(
                at.distance(want) < 1e-4,
                "{name}: glb joint {at} but the skeleton's is {want}"
            );
            named += 1;
        }
        assert_eq!(named, BONES.len(), "every bone is a joint of the glb");
    }

    #[test]
    fn glb_loads_whole_and_weighted() {
        let start = Instant::now();
        let data = build();
        let ms = start.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "glb: {} triangles read in {ms:.1} ms",
            data.positions.len() / 3
        );
        assert!(ms < 200.0, "loading the glb took {ms:.0} ms");
        assert!(!data.positions.is_empty());
        assert_eq!(data.positions.len() % 3, 0);
        assert!(data.tubes.is_empty(), "the glb has no loft tubes");
        for (j, w) in data.joints.iter().zip(&data.weights) {
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            assert!(j.iter().all(|&j| (j as usize) < BONES.len()));
        }
    }

    /// Every `body_shape` proportion of the glb body is inside its band (the loft's own checks live in
    /// `analysis::shape`).
    #[test]
    fn glb_proportions_are_in_band() {
        let reference = CatReference::get();
        let out: Vec<String> = measure(&Skin::new(&build()))
            .into_iter()
            .filter_map(|(id, v)| {
                let band = reference.shape(&id).range;
                let ok = band[0] <= f64::from(v) && f64::from(v) <= band[1];
                (!ok).then(|| format!("{id} {v:.4} outside {} .. {}", band[0], band[1]))
            })
            .collect();
        assert!(out.is_empty(), "{}", out.join("\n"));
    }
}
