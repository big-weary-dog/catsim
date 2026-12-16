//! physcat's spinal network (coupling amendment §2): Danner, Shevtsova, Frigon & Rybak 2017's 56
//! populations, read from the vendored ModelDB model file (`assets/physcat/danner2017.txt`) and integrated
//! by RK4 in the model's own time (ms), with the amendment's sensory drives (§2.4) on each leg's rhythm
//! generator. No weight or drive of the model is changed.
//!
//! - Equations as §2.2 and ModelDB's `Network::step`: conductance synapses S(w)·f(V), drives
//!   m·α + b, a persistent sodium current in the 8 rhythm-generator centres.
//! - Noise (§2.7): an Ornstein–Uhlenbeck current per population, τ 10 ms, knots every model ms and linear
//!   between them, each population its own ChaCha20 stream (`chacha`).
//! - Legs are in `LEGS` order (LF, RF, LH, RH). Cat time is model time × κ (§2.3); callers step by
//!   their cat step / κ.
//!
//! `slip` is step 1's trunk and spring-leg model (§2.8 A), built for the tests only.
#![cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "physcat-spinal step 2 drives the cat from the network"
    )
)]

pub mod chacha;
#[cfg(test)]
mod slip;

#[cfg(test)]
mod g0a;
#[cfg(test)]
mod step1;

use std::collections::HashMap;
use std::sync::LazyLock;

/// Populations, and the first `N_NAP` of them with the persistent sodium current (the RG centres).
pub const N: usize = 56;
pub const N_NAP: usize = 8;
const STATES: usize = N + N_NAP;

/// Each leg's flexor and extensor centre, `LEGS` order (LF, RF, LH, RH).
pub const RG_F: [usize; 4] = [4, 5, 0, 1];
pub const RG_E: [usize; 4] = [6, 7, 2, 3];
/// Danner's criterion for an active centre: f(V) ≥ 0.1.
pub const ACTIVE: f64 = 0.1;
/// The noise's correlation time, model ms (§2.2).
const NOISE_TAU_MS: f64 = 10.0;
/// The model's noise, pA (§2.2).
pub const NOISE_PA: f64 = 0.005;

/// The vendored model file, parsed.
pub static MODEL: LazyLock<Model> =
    LazyLock::new(|| Model::parse(include_str!("../../assets/physcat/danner2017.txt")));

/// One synapse: `from`'s output onto `to`, weight `w` (nS), excitatory or inhibitory.
#[derive(Clone, Copy, Debug)]
pub struct Synapse {
    pub from: usize,
    pub to: usize,
    pub w: f64,
    pub excitatory: bool,
}

/// One tonic drive onto `to`: conductance `slope·α + offset` (nS).
#[derive(Clone, Copy, Debug)]
pub struct Drive {
    pub to: usize,
    pub slope: f64,
    pub offset: f64,
    pub excitatory: bool,
}

/// The model file's network.
#[derive(Clone, Debug)]
pub struct Model {
    pub names: Vec<String>,
    pub synapses: Vec<Synapse>,
    pub drives: Vec<Drive>,
    pub initial: [f64; STATES],
    g_leak: [f64; N],
    e_leak: [f64; N],
    g_nap: f64,
    e_na: f64,
    e_syn_e: f64,
    e_syn_i: f64,
    c_mem: f64,
    m_k: f64,
    m_v12: f64,
    h_k: f64,
    h_v12: f64,
    h_tau: f64,
    h_tau_k: f64,
    h_tau_v12: f64,
    h_tau0: f64,
    v_max: f64,
    v_min: f64,
}

impl Model {
    /// ModelDB 234101's text format: `neuron`, `variable`, `connectionE|I A -> B : w + 0 * t` (`-o` too;
    /// the keyword, not the arrow, sets the sign),
    /// `driveE|I s * t + b -> A` (the drive's slope is per 1e-5 of α, as the model's `Network` reads it),
    /// per-population `gLeak`/`Eleak` with optional `[i:j]` ranges, scalars and `initialConditions`.
    pub fn parse(text: &str) -> Self {
        let mut names: Vec<String> = Vec::new();
        let mut vars: HashMap<&str, f64> = HashMap::new();
        let mut scalars: HashMap<&str, f64> = HashMap::new();
        let mut ranged: Vec<(&str, usize, usize, f64)> = Vec::new();
        let mut synapses = Vec::new();
        let mut drives = Vec::new();
        let mut initial = Vec::new();
        let num = |s: &str| -> f64 { s.parse().unwrap_or_else(|_| panic!("number {s}")) };
        for line in text.lines() {
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.is_empty() || t[0].starts_with("//") {
                continue;
            }
            let value = |s: &str| vars.get(s).copied().unwrap_or_else(|| num(s));
            let index = |s: &str| {
                names
                    .iter()
                    .position(|n| n == s)
                    .unwrap_or_else(|| panic!("no population {s}"))
            };
            match t[0] {
                "neuron" => {
                    assert_eq!(t[1], format!("{}:", names.len()), "{line}");
                    names.push(t[2].to_string());
                }
                "variable" => {
                    vars.insert(t[1], num(t[2]));
                }
                "connectionE" | "connectionI" => {
                    assert!(
                        matches!(t[2], "->" | "-o") && t[4] == ":" && t[6] == "+",
                        "{line}"
                    );
                    assert_eq!(num(t[7]), 0.0, "time-varying weight: {line}");
                    synapses.push(Synapse {
                        from: index(t[1]),
                        to: index(t[3]),
                        w: value(t[5]),
                        excitatory: t[0] == "connectionE",
                    });
                }
                "driveE" | "driveI" => {
                    assert!(t[2] == "*" && t[4] == "+" && t[6] == "->", "{line}");
                    drives.push(Drive {
                        to: index(t[7]),
                        slope: value(t[1]) * 1e5,
                        offset: value(t[5]),
                        excitatory: t[0] == "driveE",
                    });
                }
                "initialConditions" => initial = t[1..].iter().map(|s| num(s)).collect(),
                "gLeak" | "Eleak" if t[1].starts_with('[') => {
                    let (a, b) = t[1]
                        .trim_matches(['[', ']'])
                        .split_once(':')
                        .expect("a range");
                    ranged.push((t[0], num(a) as usize, num(b) as usize, num(t[2])));
                }
                _ if t.len() == 2 => {
                    if let Ok(v) = t[1].parse() {
                        scalars.insert(t[0], v);
                    }
                }
                _ => {}
            }
        }
        assert_eq!(names.len(), N);
        assert_eq!(scalars["N_NaP"] as usize, N_NAP);
        assert_eq!(initial.len(), STATES);
        let s = |k: &str| *scalars.get(k).unwrap_or_else(|| panic!("no {k}"));
        let mut g_leak = [s("gLeak"); N];
        let mut e_leak = [s("Eleak"); N];
        for (k, a, b, v) in ranged {
            let target = if k == "gLeak" {
                &mut g_leak
            } else {
                &mut e_leak
            };
            target[a..=b].fill(v);
        }
        Self {
            names,
            synapses,
            drives,
            initial: initial.try_into().expect("64 states"),
            g_leak,
            e_leak,
            g_nap: s("gBarNaP"),
            e_na: s("ENa"),
            e_syn_e: s("ESynE"),
            e_syn_i: s("ESynI"),
            c_mem: s("Cmem"),
            m_k: s("mk"),
            m_v12: s("mV12"),
            h_k: s("hk"),
            h_v12: s("hV12"),
            h_tau: s("htau"),
            h_tau_k: s("hTauK"),
            h_tau_v12: s("hTauV12"),
            h_tau0: s("hTau0"),
            v_max: s("Vmax"),
            v_min: s("Vmin"),
        }
    }

    /// A population's output f(V).
    pub fn output(&self, v: f64) -> f64 {
        ((v - self.v_min) / (self.v_max - self.v_min)).clamp(0.0, 1.0)
    }
}

/// The sensory drives of §2.4, per leg (`LEGS` order), nS, as the network receives them (after delay).
#[derive(Clone, Copy, Debug, Default)]
pub struct Afferents {
    /// Inhibitory onto the flexor centre: w_L·n̂.
    pub load_flexor: [f64; 4],
    /// Excitatory onto the extensor centre: w_LE·n̂.
    pub load_extensor: [f64; 4],
    /// Excitatory onto the flexor centre: w_H × the hip signal.
    pub hip: [f64; 4],
}

impl Afferents {
    /// §2.4's terms from load n̂ (BW) and the hip signal (0–1), with w_LE = w_L.
    pub fn from_signals(w_l: f64, w_h: f64, load: [f64; 4], hip: [f64; 4]) -> Self {
        Self {
            load_flexor: load.map(|n| w_l * n),
            load_extensor: load.map(|n| w_l * n),
            hip: hip.map(|h| w_h * h),
        }
    }
}

/// Seeded OU noise: one ChaCha stream per population, knots every model ms.
#[derive(Clone, Debug)]
struct Noise {
    sigma: f64,
    streams: Vec<chacha::Stream>,
    /// Knots k-3..=k by k mod 4, with `newest` = k.
    knots: [[f64; N]; 4],
    newest: i64,
}

impl Noise {
    fn new(seed: u64, sigma: f64) -> Self {
        Self {
            sigma,
            streams: (0..N as u32)
                .map(|i| chacha::Stream::new(seed, i))
                .collect(),
            knots: [[0.0; N]; 4],
            newest: 0,
        }
    }

    /// Makes the knots up to `k` exist.
    fn extend(&mut self, k: i64) {
        let a = 1.0 - 1.0 / NOISE_TAU_MS;
        let b = (2.0 / NOISE_TAU_MS).sqrt();
        while self.newest < k {
            let prev = self.knots[self.newest.rem_euclid(4) as usize];
            self.newest += 1;
            let next = &mut self.knots[self.newest.rem_euclid(4) as usize];
            for (i, s) in self.streams.iter_mut().enumerate() {
                next[i] = prev[i] * a + b * s.gaussian();
            }
        }
    }

    /// The current of population `i` at model time `t`, pA (knots up to ⌊t⌋ + 1 exist).
    fn at(&self, i: usize, t: f64) -> f64 {
        let k = t.floor();
        let fr = t - k;
        let k = k as i64;
        let a = self.knots[k.rem_euclid(4) as usize][i];
        let b = self.knots[(k + 1).rem_euclid(4) as usize][i];
        self.sigma * (a + (b - a) * fr)
    }
}

/// The network's state and model time.
#[derive(Clone, Debug)]
pub struct Network {
    pub x: [f64; STATES],
    /// Model time, ms.
    pub t: f64,
    noise: Option<Noise>,
}

impl Default for Network {
    fn default() -> Self {
        Self::new()
    }
}

impl Network {
    /// The model file's initial state, noise off.
    pub fn new() -> Self {
        Self {
            x: MODEL.initial,
            t: 0.0,
            noise: None,
        }
    }

    /// The model file's initial state with seeded noise of `sigma` pA.
    pub fn with_noise(seed: u64, sigma: f64) -> Self {
        Self {
            noise: (sigma > 0.0).then(|| Noise::new(seed, sigma)),
            ..Self::new()
        }
    }

    /// The flexor centre's output f(V_F) for a leg.
    pub fn flexor(&self, leg: usize) -> f64 {
        MODEL.output(self.x[RG_F[leg]])
    }

    /// The extensor centre's output f(V_E) for a leg.
    pub fn extensor(&self, leg: usize) -> f64 {
        MODEL.output(self.x[RG_E[leg]])
    }

    /// Whether a leg's flexor centre is active (state F).
    pub fn flexing(&self, leg: usize) -> bool {
        self.flexor(leg) >= ACTIVE
    }

    /// One RK4 step of `h` model ms at drive `alpha` and afferents `aff`, both held over the step.
    pub fn step(&mut self, h: f64, alpha: f64, aff: &Afferents) {
        let m = &*MODEL;
        // Tonic conductances, excitatory and inhibitory, per population.
        let mut g_e = [0.0; N];
        let mut g_i = [0.0; N];
        for d in &m.drives {
            let g = d.slope * alpha + d.offset;
            if d.excitatory {
                g_e[d.to] += g;
            } else {
                g_i[d.to] += g;
            }
        }
        for leg in 0..4 {
            g_i[RG_F[leg]] += aff.load_flexor[leg];
            g_e[RG_E[leg]] += aff.load_extensor[leg];
            g_e[RG_F[leg]] += aff.hip[leg];
        }
        if let Some(n) = &mut self.noise {
            n.extend((self.t + h).floor() as i64 + 1);
        }
        let x = self.x;
        let t = self.t;
        let k1 = self.deriv(t, &x, &g_e, &g_i);
        let y = add(&x, &k1, 0.5 * h);
        let k2 = self.deriv(t + 0.5 * h, &y, &g_e, &g_i);
        let y = add(&x, &k2, 0.5 * h);
        let k3 = self.deriv(t + 0.5 * h, &y, &g_e, &g_i);
        let y = add(&x, &k3, h);
        let k4 = self.deriv(t + h, &y, &g_e, &g_i);
        for i in 0..STATES {
            self.x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        self.t += h;
    }

    fn deriv(&self, t: f64, x: &[f64; STATES], g_e: &[f64; N], g_i: &[f64; N]) -> [f64; STATES] {
        let m = &*MODEL;
        let mut d = [0.0; STATES];
        let mut f = [0.0; N];
        for i in 0..N {
            f[i] = m.output(x[i]);
        }
        for i in 0..N {
            d[i] = -m.g_leak[i] * (x[i] - m.e_leak[i])
                - g_e[i] * (x[i] - m.e_syn_e)
                - g_i[i] * (x[i] - m.e_syn_i);
        }
        for s in &m.synapses {
            let e = if s.excitatory { m.e_syn_e } else { m.e_syn_i };
            d[s.to] -= s.w.max(0.0) * f[s.from] * (x[s.to] - e);
        }
        if let Some(n) = &self.noise {
            for (i, di) in d.iter_mut().enumerate().take(N) {
                *di -= n.at(i, t);
            }
        }
        for i in 0..N_NAP {
            let v = x[i];
            let h = x[N + i];
            let mi = 1.0 / (1.0 + ((v - m.m_v12) / m.m_k).exp());
            let h_inf = 1.0 / (1.0 + ((v - m.h_v12) / m.h_k).exp());
            let tau = m.h_tau0 + (m.h_tau - m.h_tau0) / ((v - m.h_tau_v12) / m.h_tau_k).cosh();
            d[i] -= m.g_nap * mi * h * (v - m.e_na);
            d[N + i] = (h_inf - h) / tau;
        }
        for di in d.iter_mut().take(N) {
            *di /= m.c_mem;
        }
        d
    }
}

fn add(x: &[f64; STATES], k: &[f64; STATES], h: f64) -> [f64; STATES] {
    std::array::from_fn(|i| x[i] + h * k[i])
}

/// The isolated network's steady cycle at one α, noise off, model ms: LH's period and flexion, and the
/// other centres' onset phases from LH's (§2.5's T_F/T_E table; step 1's walk phase).
#[derive(Clone, Copy, Debug)]
pub struct Cycle {
    pub period: f64,
    pub t_f: f64,
    /// Onset phases of RH, LF and RF from LH's.
    pub lr_hind: f64,
    pub homolateral: f64,
    pub diagonal: f64,
}

impl Cycle {
    pub fn t_e(&self) -> f64 {
        self.period - self.t_f
    }

    /// Each leg's onset phase from LH's, `LEGS` order.
    pub fn phases(&self) -> [f64; 4] {
        [self.homolateral, self.diagonal, 0.0, self.lr_hind]
    }
}

static CYCLES: LazyLock<std::sync::Mutex<HashMap<u64, Cycle>>> = LazyLock::new(Default::default);

/// The isolated cycle at `alpha` (12 s of model time from the file's state, the last 5 LH cycles).
pub fn isolated_cycle(alpha: f64) -> Cycle {
    if let Some(c) = CYCLES.lock().expect("cycles").get(&alpha.to_bits()) {
        return *c;
    }
    let mut net = Network::new();
    let aff = Afferents::default();
    let mut on: [Vec<f64>; 4] = Default::default();
    let mut off: [Vec<f64>; 4] = Default::default();
    let mut prev: [f64; 4] = std::array::from_fn(|l| net.flexor(l));
    while net.t < 12_000.0 {
        let t0 = net.t;
        net.step(1.0, alpha, &aff);
        for leg in 0..4 {
            let f = net.flexor(leg);
            if (prev[leg] >= ACTIVE) != (f >= ACTIVE) {
                let tc = t0 + (ACTIVE - prev[leg]) / (f - prev[leg]);
                if f >= ACTIVE {
                    &mut on[leg]
                } else {
                    &mut off[leg]
                }
                .push(tc);
            }
            prev[leg] = f;
        }
    }
    let lh = &on[2];
    let n = lh.len();
    assert!(n >= 7, "no rhythm at alpha {alpha}");
    let cyc: Vec<(f64, f64)> = (n - 6..n - 1).map(|i| (lh[i], lh[i + 1])).collect();
    let period = cyc.iter().map(|(a, b)| b - a).sum::<f64>() / 5.0;
    let t_f = cyc
        .iter()
        .map(|&(a, _)| off[2].iter().find(|t| **t > a).expect("an offset") - a)
        .sum::<f64>()
        / 5.0;
    let phase = |leg: usize| {
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for &(a, b) in &cyc {
            let t = on[leg]
                .iter()
                .min_by(|x, y| (**x - a).abs().total_cmp(&(**y - a).abs()))
                .expect("an onset");
            let th = std::f64::consts::TAU * (t - a) / (b - a);
            re += th.cos();
            im += th.sin();
        }
        (im.atan2(re) / std::f64::consts::TAU).rem_euclid(1.0)
    };
    let c = Cycle {
        period,
        t_f,
        lr_hind: phase(3),
        homolateral: phase(0),
        diagonal: phase(1),
    };
    CYCLES.lock().expect("cycles").insert(alpha.to_bits(), c);
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centres_are_the_model_files_rhythm_generators() {
        let side = ["L", "R", "L", "R"];
        let girdle = ["front", "front", "hind", "hind"];
        for leg in 0..4 {
            let (s, g) = (side[leg], girdle[leg]);
            assert_eq!(MODEL.names[RG_F[leg]], format!("RGF_NaP_{s}_{g}"));
            assert_eq!(MODEL.names[RG_E[leg]], format!("RGE_NaP_{s}_{g}"));
        }
    }

    /// §2.7: the same seed gives a bit-identical network trajectory.
    #[test]
    fn same_seed_same_trajectory() {
        let trace = || {
            let aff = Afferents::from_signals(1.0, 0.1, [0.29, 0.29, 0.21, 0.21], [0.0; 4]);
            let mut net = Network::with_noise(7, NOISE_PA);
            let mut out = Vec::new();
            for _ in 0..3000 {
                net.step(1.0, 0.05, &aff);
                out.extend((0..4).flat_map(|l| [net.flexor(l), net.extensor(l)].map(f64::to_bits)));
            }
            out
        };
        assert_eq!(trace(), trace());
    }
}
