//! The engine-gap probe: MuJoCo (the trainer's engine) stepping the learned walk's cat inside the game, in place
//! of the ABA solver. Off unless `CATSIM_MUJOCO` names a folder made by `tools/engine-gap/build.sh`, which holds
//! MuJoCo's library, a small C shim over it and the trainer's own MJCF of the 31-body cat.
//!
//! Only the integration is swapped. The cat's state stays in its `Aba` (pose, rates, paw forces), so the policy,
//! its observation, the drives and every test read the same thing on both engines. Each substep is the trainer's
//! (`tools/gpu-learn/sim.py`): the drive's law at the start rate, boxed by the Hill caps with the other joints
//! still, through `qfrc_applied`.
//!
//! `CATSIM_MJ_OPTS` moves one parameter at a time towards the game's (comma separated, see `Opts`).

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

use bevy::math::{DQuat, DVec3};

use super::aba::solver::{Aba, Drive, Pad, Settings};
use super::aba::spatial::Motion;
use super::aba::world::Obstacle;

type Handle = *mut c_void;

/// The shim's calls (`tools/engine-gap/mjcat.c`), and the cat's MJCF.
struct Shim {
    new: unsafe extern "C" fn(*const c_char, c_int, *mut c_char, c_int) -> Handle,
    free: unsafe extern "C" fn(Handle),
    sizes: unsafe extern "C" fn(Handle, *mut c_int),
    id: unsafe extern "C" fn(Handle, c_int, *const c_char) -> c_int,
    geom_name: unsafe extern "C" fn(Handle, c_int) -> *const c_char,
    joint: unsafe extern "C" fn(Handle, c_int, *mut c_int, *mut c_int),
    ptr: unsafe extern "C" fn(Handle, c_int) -> *mut f64,
    step: unsafe extern "C" fn(Handle),
    forward: unsafe extern "C" fn(Handle),
    ncon: unsafe extern "C" fn(Handle) -> c_int,
    contact: unsafe extern "C" fn(Handle, c_int, *mut c_int, *mut f64, *mut f64),
    contact_params: unsafe extern "C" fn(Handle, f64, f64, f64, f64),
    limit_params: unsafe extern "C" fn(Handle, f64, f64, f64, f64),
    cone: unsafe extern "C" fn(Handle, c_int, f64),
    no_refsafe: unsafe extern "C" fn(Handle),
    xml: String,
    _lib: libloading::Library,
}

const MJ_GEOM_JOINT: c_int = 3; // mjOBJ_JOINT

/// The folder `CATSIM_MUJOCO` names, if set.
pub fn folder() -> Option<PathBuf> {
    std::env::var_os("CATSIM_MUJOCO").map(PathBuf::from)
}

fn shim() -> &'static Shim {
    static SHIM: OnceLock<Shim> = OnceLock::new();
    SHIM.get_or_init(|| {
        let dir = folder().expect("CATSIM_MUJOCO is set");
        let path = dir.join("libmjcat.so");
        let xml = std::fs::read_to_string(dir.join("cat31.xml")).expect("cat31.xml");
        // SAFETY: the shim and MuJoCo have no load-time side effects, and each symbol's type is its C one.
        unsafe {
            let lib = libloading::Library::new(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            macro_rules! sym {
                ($name:literal) => {
                    *lib.get($name).expect("a shim symbol")
                };
            }
            Shim {
                new: sym!(b"mjc_new"),
                free: sym!(b"mjc_free"),
                sizes: sym!(b"mjc_sizes"),
                id: sym!(b"mjc_id"),
                geom_name: sym!(b"mjc_geom_name"),
                joint: sym!(b"mjc_joint"),
                ptr: sym!(b"mjc_ptr"),
                step: sym!(b"mjc_step"),
                forward: sym!(b"mjc_forward"),
                ncon: sym!(b"mjc_ncon"),
                contact: sym!(b"mjc_contact"),
                contact_params: sym!(b"mjc_contact_params"),
                limit_params: sym!(b"mjc_limit_params"),
                cone: sym!(b"mjc_cone"),
                no_refsafe: sym!(b"mjc_no_refsafe"),
                xml,
                _lib: lib,
            }
        }
    })
}

/// One parameter each, from the trainer's value towards the game's.
#[derive(Debug, Clone, Copy, Default)]
pub struct Opts {
    /// `contact=<k>:<b>`: every contact's spring and damping in MuJoCo's units (1/s², 1/s; the trainer's 0.005 1
    /// is 40 800 and 404).
    pub contact: Option<(f64, f64)>,
    /// `limits=<k>:<b>`: the same for the joint limits (the trainer leaves MuJoCo's default, 0.02 1).
    pub limits: Option<(f64, f64)>,
    /// `caps=moving`: the Hill caps see the leg's other joints turning, as the game's.
    pub caps_moving: bool,
    /// `arm=actual`: each hinge's implicit-drive armature follows the stiffness asked, as the game's, not the hold's.
    pub arm_actual: bool,
    /// `arm=boxed`: and is dropped while the hinge is at its cap, as the game's.
    pub arm_boxed: bool,
    /// `cone=<impratio>`: a round friction cone, and how much stiffer friction is than the normal (MuJoCo's 1).
    pub elliptic: Option<f64>,
    /// `mu=<scale>`: every friction coefficient scaled.
    pub mu: Option<f64>,
    /// `loads=step`: the policy reads the paw loads of the last substep, as the game's, not at the state it ends in.
    pub loads_step: bool,
}

impl Opts {
    pub fn parse(s: &str) -> Self {
        let mut o = Self::default();
        for part in s.split(',').filter(|p| !p.is_empty()) {
            let (key, value) = part.split_once('=').expect("key=value");
            let pair = || {
                let (k, b) = value.split_once(':').expect("k:b");
                Some((k.parse().expect("k"), b.parse().expect("b")))
            };
            match (key, value) {
                ("contact", _) => o.contact = pair(),
                ("limits", _) => o.limits = pair(),
                ("caps", "moving") => o.caps_moving = true,
                ("arm", "actual") => o.arm_actual = true,
                ("arm", "boxed") => (o.arm_actual, o.arm_boxed) = (true, true),
                ("cone", _) => o.elliptic = Some(value.parse().expect("impratio")),
                ("mu", _) => o.mu = Some(value.parse().expect("a scale")),
                ("loads", "step") => o.loads_step = true,
                _ => panic!("CATSIM_MJ_OPTS: {part}"),
            }
        }
        o
    }

    pub fn from_env() -> Self {
        std::env::var("CATSIM_MJ_OPTS").map_or_else(|_| Self::default(), |s| Self::parse(&s))
    }
}

/// MuJoCo's model and data for one cat on one level.
pub struct Mj {
    h: Handle,
    opts: Opts,
    nq: usize,
    nv: usize,
    /// Each link's position and velocity address (the root's unused).
    adr: Vec<(usize, usize)>,
    /// Each geom's paw, if it is one, and whether it is the cat's.
    geoms: Vec<(Option<usize>, bool)>,
    /// The level it was made on: where each obstacle is.
    level: Vec<(DVec3, DQuat)>,
    /// The MJCF's armature by velocity address, and each link's tissue part of it.
    arm0: Vec<f64>,
    tissue: Vec<f64>,
}

// SAFETY: a handle's model and data belong to this value alone, and MuJoCo keeps no per-thread state for them.
unsafe impl Send for Mj {}

impl Drop for Mj {
    fn drop(&mut self) {
        // SAFETY: made by `new`, freed once.
        unsafe { (shim().free)(self.h) }
    }
}

fn placed(obstacles: &[Obstacle]) -> Vec<(DVec3, DQuat)> {
    obstacles.iter().map(|o| (o.at, o.rot)).collect()
}

/// The trainer's MJCF with its floor plane replaced by the level's boxes.
fn with_level(xml: &str, obstacles: &[Obstacle]) -> String {
    let start = xml.find("<geom name=\"floor\"").expect("a floor");
    let end = start + xml[start..].find("/>").expect("the floor's end") + 2;
    let mut boxes = String::new();
    for (i, o) in obstacles.iter().enumerate() {
        let c = o
            .collider
            .shape_scaled()
            .as_cuboid()
            .expect("the probe's level is boxes");
        let e = c.half_extents;
        let (p, q) = (o.at, o.rot);
        boxes += &format!(
            "<geom name=\"level{i}\" type=\"box\" size=\"{} {} {}\" pos=\"{} {} {}\" quat=\"{} {} {} {}\" \
             contype=\"0\" conaffinity=\"1\" condim=\"3\" friction=\"1 0.005 0.0001\" solref=\"0.005 1\" \
             solimp=\"0.95 0.99 0.001\"/>\n",
            e.x, e.y, e.z, p.x, p.y, p.z, q.w, q.x, q.y, q.z
        );
    }
    format!("{}{boxes}{}", &xml[..start], &xml[end..])
}

/// Sets each cat geom's friction to its coefficient against the level's: the game combines the pair's two, MuJoCo
/// takes one geom's. The level's boxes must share one material.
fn with_friction(xml: String, cat: &Aba, obstacles: &[Obstacle], scale: f64) -> String {
    let Some(first) = obstacles.first() else {
        return xml;
    };
    assert!(
        obstacles.iter().all(|o| o.friction == first.friction),
        "the probe's level has one friction"
    );
    let mut out = xml;
    for l in &cat.tree.links {
        for (s, shape) in l.shapes.iter().enumerate() {
            let name = match shape.paw {
                Some(_) => format!("\"{}.paw\"", l.name),
                None => format!("\"{}.{s}\"", l.name),
            };
            let at = out.find(&format!("<geom name={name}")).expect("a cat geom");
            let f = at + out[at..].find("friction=\"").expect("its friction") + 10;
            let end = f + out[f..].find(' ').expect("three numbers");
            let mu = scale * f64::from(shape.friction.combine(first.friction).dynamic_coefficient);
            out.replace_range(f..end, &mu.to_string());
        }
    }
    out
}

impl Mj {
    /// `cat`'s MuJoCo twin on `obstacles`.
    pub fn new(cat: &Aba, obstacles: &[Obstacle], opts: Opts) -> Self {
        let s = shim();
        let xml = with_friction(
            with_level(&s.xml, obstacles),
            cat,
            obstacles,
            opts.mu.unwrap_or(1.0),
        );
        let mut err = [0 as c_char; 1000];
        // SAFETY: the buffers outlive the calls and their lengths are passed; ids are checked before use.
        unsafe {
            let h = (s.new)(
                xml.as_ptr().cast(),
                xml.len() as c_int,
                err.as_mut_ptr(),
                1000,
            );
            assert!(
                !h.is_null(),
                "MuJoCo: {}",
                CStr::from_ptr(err.as_ptr()).to_string_lossy()
            );
            let mut n = [0; 4];
            (s.sizes)(h, n.as_mut_ptr());
            let links = &cat.tree.links;
            let adr: Vec<(usize, usize)> = links
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    if i == 0 {
                        return (0, 0);
                    }
                    let name = CString::new(l.name.as_str()).expect("a name");
                    let j = (s.id)(h, MJ_GEOM_JOINT, name.as_ptr());
                    assert!(j >= 0, "no joint {}", l.name);
                    let (mut q, mut v) = (0, 0);
                    (s.joint)(h, j, &mut q, &mut v);
                    (q as usize, v as usize)
                })
                .collect();
            let geoms = (0..n[2])
                .map(|g| {
                    let name = CStr::from_ptr((s.geom_name)(h, g)).to_string_lossy();
                    let paw = name.strip_suffix(".paw").map(|link| {
                        links
                            .iter()
                            .filter(|l| l.name == link)
                            .flat_map(|l| &l.shapes)
                            .find_map(|s| s.paw)
                            .expect("the paw's leg")
                    });
                    (paw, !name.starts_with("level"))
                })
                .collect();
            let nv = n[1] as usize;
            let arm0 = std::slice::from_raw_parts((s.ptr)(h, 4), nv).to_vec();
            let direct = |k: f64, b: f64| (-k, -b);
            if let Some((k, b)) = opts.contact {
                let (r0, r1) = direct(k, b);
                (s.contact_params)(h, r0, r1, 0.95, 0.99);
            }
            if let Some((k, b)) = opts.limits {
                let (r0, r1) = direct(k, b);
                (s.limit_params)(h, r0, r1, 0.95, 0.99);
            }
            if opts.contact.is_some() || opts.limits.is_some() {
                (s.no_refsafe)(h);
            }
            if let Some(impratio) = opts.elliptic {
                (s.cone)(h, 1, impratio);
            }
            Self {
                h,
                opts,
                nq: n[0] as usize,
                nv,
                adr,
                geoms,
                level: placed(obstacles),
                arm0,
                tissue: links.iter().map(|l| l.passive.armature).collect(),
            }
        }
    }

    fn slice(&mut self, which: c_int) -> &mut [f64] {
        let n = if which == 0 { self.nq } else { self.nv };
        // SAFETY: MuJoCo's arrays of these lengths, alive as long as `self`, borrowed with it.
        unsafe { std::slice::from_raw_parts_mut((shim().ptr)(self.h, which), n) }
    }

    /// The cat's pose and rates into MuJoCo (its root origin and world velocity; MuJoCo's free joint turns in
    /// the body's frame).
    fn load(&mut self, cat: &Aba) {
        let a = cat;
        let (p, r) = (a.root_at, a.root_rot);
        let (v, w) = (a.root_vel.at(p), r.inverse() * a.root_vel.w);
        self.slice(0)[..7].copy_from_slice(&[p.x, p.y, p.z, r.w, r.x, r.y, r.z]);
        self.slice(1)[..6].copy_from_slice(&[v.x, v.y, v.z, w.x, w.y, w.z]);
        for i in 1..a.n() {
            let (q, d) = self.adr[i];
            self.slice(0)[q] = a.q[i];
            self.slice(1)[d] = a.qd[i];
        }
    }

    fn store(&mut self, cat: &mut Aba) {
        let a = cat;
        let q = self.slice(0).to_vec();
        let p = DVec3::new(q[0], q[1], q[2]);
        let r = DQuat::from_xyzw(q[4], q[5], q[6], q[3]).normalize();
        for i in 1..a.q.len() {
            a.q[i] = q[self.adr[i].0];
        }
        let v = self.slice(1).to_vec();
        let w = r * DVec3::new(v[3], v[4], v[5]);
        a.root_vel = Motion {
            w,
            v: DVec3::new(v[0], v[1], v[2]) - w.cross(p),
        };
        for i in 1..a.q.len() {
            a.qd[i] = v[self.adr[i].1];
        }
        (a.root_at, a.root_rot) = (p, r);
    }

    /// One substep of `h` from `cat`'s state under its drives, back into it.
    pub fn substep(&mut self, cat: &mut Aba, h: f64) {
        self.load(cat);
        let n = cat.n();
        let mut tau = vec![0.0; n];
        for i in 1..n {
            let Drive::Law {
                k,
                c,
                theta_eq,
                group,
            } = cat.drives[i]
            else {
                continue;
            };
            let (th, w) = (cat.q[i], cat.qd[i]);
            let law = k * (theta_eq - th) - (c + h * k) * w;
            let others: &[f64] = if self.opts.caps_moving { &cat.qd } else { &[] };
            tau[i] = group.map_or(law, |g| {
                let [down, up] = cat.caps.caps_moving(i, g, th, w, 1.0, others);
                law.clamp(-down, up)
            });
            cat.capped[i] = tau[i] != law;
            let d = self.adr[i].1;
            self.slice(2)[d] = tau[i];
            if self.opts.arm_actual {
                // The MJCF's is the hold's gains' (and the tissue's); its own part is h·(c + h·k).
                let p = &cat.tree.links[i].passive;
                let boxed = self.opts.arm_boxed && cat.capped[i];
                let drive = if boxed { 0.0 } else { h * (c + h * k) };
                self.slice(4)[d] = p.armature + drive;
            }
        }
        // SAFETY: a live handle.
        unsafe { (shim().step)(self.h) };
        self.contacts(cat);
        for i in 1..n {
            // What the hinge gets: the applied torque less what the implicit drive's armature takes back.
            let d = self.adr[i].1;
            let arm = self.slice(4)[d] - self.tissue[i];
            cat.drive_torque[i] = tau[i] - arm * self.slice(3)[d];
        }
        self.store(cat);
    }

    /// The contacts' forces at the state now into the cat's paw forces, as the trainer's observation reads them.
    pub fn measure(&mut self, cat: &mut Aba) {
        self.load(cat);
        // SAFETY: a live handle.
        unsafe { (shim().forward)(self.h) };
        self.contacts(cat);
    }

    fn contacts(&mut self, cat: &mut Aba) {
        let s = shim();
        let mut paws = [DVec3::ZERO; 4];
        let (mut pad, mut deep) = (0.0f64, 0.0f64);
        // SAFETY: a live handle, and indices under its contact count.
        unsafe {
            for i in 0..(s.ncon)(self.h) {
                let (mut g, mut dist, mut f) = ([0; 2], 0.0, [0.0; 3]);
                (s.contact)(self.h, i, g.as_mut_ptr(), &mut dist, f.as_mut_ptr());
                // The force is geom 2's from geom 1.
                let second = self.geoms[g[1] as usize].1;
                let own = if second { g[1] } else { g[0] };
                let f = DVec3::from_array(f) * if second { 1.0 } else { -1.0 };
                match self.geoms[own as usize].0 {
                    Some(leg) => {
                        paws[leg] += f;
                        pad = pad.max(-dist);
                    }
                    None => deep = deep.max(-dist),
                }
            }
        }
        cat.paw_forces = paws;
        (cat.max_pad, cat.max_penetration) = (pad, deep);
    }

    /// MuJoCo's armature as compiled (the trainer's), for a report.
    pub fn trainer_armature(&self, link: usize) -> f64 {
        self.arm0[self.adr[link].1]
    }
}

/// What the solver does differently for the probe, from `CATSIM_ABA_OPTS` (comma separated; nothing when unset):
/// `caps=still`, `limits=<k>:<b>` (MuJoCo's soft limits), `pad=<N/m>:<s/m>` (a linear paw pad and its damping),
/// `cone=pyramid`, `mu=<scale>`, `creep=<m/s per N>`.
pub fn solver_switches(mut s: Settings) -> Settings {
    let Ok(opts) = std::env::var("CATSIM_ABA_OPTS") else {
        return s;
    };
    for part in opts.split(',').filter(|p| !p.is_empty()) {
        let (key, value) = part.split_once('=').expect("key=value");
        let pair = || -> (f64, f64) {
            let (a, b) = value.split_once(':').expect("a:b");
            (a.parse().expect("a number"), b.parse().expect("a number"))
        };
        match (key, value) {
            ("caps", "still") => s.caps_still = true,
            ("cone", "pyramid") => s.pyramid = true,
            ("mu", _) => s.friction_scale = value.parse().expect("a scale"),
            ("creep", _) => s.creep = value.parse().expect("m/s per N"),
            ("limits", _) => {
                let (k, b) = pair();
                s.soft_limits = Some((k, b, 0.95));
            }
            ("pad", _) if s.pad.is_some() => {
                let (k, alpha) = pair();
                s.pad = Some(Pad { k, n: 1.0, alpha });
            }
            ("pad", _) => {}
            _ => panic!("CATSIM_ABA_OPTS: {part}"),
        }
    }
    s
}

/// The trainer's substeps per control step: its policy reads the paw loads at the state each ends in.
const CONTROL_SUBSTEPS: usize = 8;

/// One substep, logged: the state after it, by link, and what acted over it.
#[derive(Debug, Clone, Default)]
pub struct Substep {
    pub q: Vec<f64>,
    pub qd: Vec<f64>,
    pub torque: Vec<f64>,
    pub capped: Vec<bool>,
    pub root: DVec3,
    pub paw_forces: [DVec3; 4],
    /// Each paw's horizontal speed at its lowest point, m/s, and that point's height, m.
    pub slip: [f64; 4],
    pub low: [f64; 4],
    /// The same substep from the same start, on MuJoCo.
    pub shadow: Option<Box<Substep>>,
}

impl Substep {
    fn of(aba: &mut Aba) -> Self {
        let states = aba.states();
        let (mut slip, mut low) = ([0.0; 4], [0.0; 4]);
        for (l, &(at, rot, v, w)) in aba.tree.links.iter().zip(&states) {
            for shape in &l.shapes {
                if let Some(leg) = shape.paw {
                    let ball = shape.collider.shape_scaled().as_ball();
                    let r = ball.map_or(0.0, |b| f64::from(b.radius));
                    let p = at + rot * shape.offset - DVec3::Y * r;
                    let u = v + w.cross(p - (at + rot * (l.com - l.origin)));
                    (slip[leg], low[leg]) = (u.x.hypot(u.z), p.y);
                }
            }
        }
        Self {
            q: aba.q.clone(),
            qd: aba.qd.clone(),
            torque: aba.drive_torque.clone(),
            capped: aba.capped.clone(),
            root: aba.root_at,
            paw_forces: aba.paw_forces,
            slip,
            low,
            shadow: None,
        }
    }
}

/// How cats made on this thread from now on are stepped (`setup`): the engine, and what is logged.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Mode {
    pub mujoco: bool,
    pub log: bool,
    /// With `log`: each substep also taken once by MuJoCo from the same start.
    pub shadow: bool,
}

thread_local! {
    static MODE: Cell<Option<Mode>> = const { Cell::new(None) };
    static LOG: RefCell<Vec<Substep>> = const { RefCell::new(Vec::new()) };
}

/// Sets `Mode` for this thread, clearing its log. Without it, cats run on MuJoCo when `CATSIM_MUJOCO` is set.
pub fn setup(mode: Mode) {
    MODE.set(Some(mode));
    LOG.take();
}

/// This thread's log so far, emptied.
pub fn take_log() -> Vec<Substep> {
    LOG.take()
}

/// One `Aba`'s part in the probe.
#[derive(Default)]
pub struct Probe {
    mode: Mode,
    mj: Option<Box<Mj>>,
    done: usize,
}

impl Clone for Probe {
    /// A copy makes its own MuJoCo at its first substep.
    fn clone(&self) -> Self {
        Self {
            mode: self.mode,
            mj: None,
            done: self.done,
        }
    }
}

impl Probe {
    pub fn new() -> Self {
        let mode = MODE.get().unwrap_or_else(|| Mode {
            mujoco: folder().is_some(),
            ..Mode::default()
        });
        Self {
            mode,
            ..Self::default()
        }
    }

    pub fn on(&self) -> bool {
        self.mode != Mode::default()
    }

    /// One substep of `aba`: `solve` on the solver, or MuJoCo's in its place.
    pub fn substep(&mut self, aba: &mut Aba, h: f64, solve: impl FnOnce(&mut Aba)) {
        if self.mode.mujoco || self.mode.shadow {
            let stale = |mj: &Box<Mj>| mj.level != placed(&aba.obstacles);
            if self.mj.as_ref().is_none_or(stale) {
                self.mj = Some(Box::new(Mj::new(aba, &aba.obstacles, Opts::from_env())));
            }
        }
        let shadow = (self.mode.shadow && !self.mode.mujoco).then(|| {
            let mut twin = aba.clone();
            self.mj.as_mut().expect("made above").substep(&mut twin, h);
            Box::new(Substep::of(&mut twin))
        });
        if self.mode.mujoco {
            self.mj.as_mut().expect("made above").substep(aba, h);
        } else {
            solve(aba);
        }
        self.done += 1;
        if self.mode.log {
            let mut s = Substep::of(aba);
            s.shadow = shadow;
            LOG.with_borrow_mut(|log| log.push(s));
        }
        if self.mode.mujoco && self.done.is_multiple_of(CONTROL_SUBSTEPS) {
            let mj = self.mj.as_mut().expect("made above");
            if !mj.opts.loads_step {
                mj.measure(aba);
            }
        }
    }
}
