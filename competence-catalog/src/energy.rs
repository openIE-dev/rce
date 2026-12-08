//! Measured and reported joules for competence execution — D.11 provenance made real.
//!
//! Strict 4-tier evidence separation (`measured_j ⊥ reported_j ⊥ est_j ⊥ unmetered`):
//! - `MeasuredShunt` (`measured_j`): physical DC rail shunt monitors (`TI INA3221` 3-channel
//!   module rails `VDD_GPU` + `VDD_CPU_SOC_MSS` + `VIN_SYS_5V0`, and `TI INA238` carrier input
//!   shunt via Linux `hwmon`), integrated over monotonic `dt` with pre/post idle-drift gating
//!   (`Falsifier 6 <= 5.0%`). Upstream carrier (`ina238`) and downstream module (`ina3221`)
//!   shunts are never summed together (preventing double counting).
//! - `ReportedCounter` (`reported_j`): OS/SoC cumulative hardware energy counters (`macOS
//!   IOReport` package rails, `Linux powercap RAPL`).
//! - `ModelledEst` (`est_j`): analytical floor priors (~1 uJ G0 lookup).
//! - `Unmetered`: no meter attached or measurement refused.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rce_energy::attrib::Sample;
use rce_energy::meter::{now_ns, Meter, MeterError};
use serde::{Deserialize, Serialize};

/// Orthogonal D.11 energy evidence classes (`measured_j ⊥ reported_j ⊥ est_j ⊥ unmetered`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EnergyEvidenceClass {
    /// Physical inline DC voltage/current shunt (`TI INA3221`, `TI INA238`).
    MeasuredShunt,
    /// SoC/OS cumulative energy counter (`RAPL`, `IOReport`, `NVML`).
    ReportedCounter,
    /// Analytical model / table estimate.
    ModelledEst,
    /// Unmetered execution.
    Unmetered,
}

impl EnergyEvidenceClass {
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::MeasuredShunt => "measured_j",
            Self::ReportedCounter => "reported_j",
            Self::ModelledEst => "est_j",
            Self::Unmetered => "unmetered",
        }
    }
}

/// Provenance-typed microjoule quantity that refuses cross-class addition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypedJoules {
    pub class: EnergyEvidenceClass,
    pub microjoules: u64,
    pub source: String,
}

impl TypedJoules {
    pub fn new(class: EnergyEvidenceClass, microjoules: u64, source: impl Into<String>) -> Self {
        Self {
            class,
            microjoules,
            source: source.into(),
        }
    }

    /// Combine two energy readings only if their `EnergyEvidenceClass` matches.
    /// Cross-class addition (`measured_j + reported_j`, `measured_j + est_j`, etc.) is refused.
    pub fn checked_add(&self, other: &Self) -> Result<Self, String> {
        if self.class != other.class {
            return Err(format!(
                "D.11 provenance violation: cannot add {} ({}) and {} ({})",
                self.class.as_tag(),
                self.source,
                other.class.as_tag(),
                other.source
            ));
        }
        let merged_src = if self.source == other.source {
            self.source.clone()
        } else {
            format!("{}+{}", self.source, other.source)
        };
        Ok(Self {
            class: self.class,
            microjoules: self.microjoules.saturating_add(other.microjoules),
            source: merged_src,
        })
    }
}

/// One physical DC rail channel inside a Linux `hwmon` shunt monitor (`TI INA3221` / `TI INA238`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShuntRailSpec {
    pub chip: String,
    pub hwmon_dir: String,
    pub label: String,
    pub power_uw_path: Option<PathBuf>,
    pub voltage_mv_path: Option<PathBuf>,
    pub current_ma_path: Option<PathBuf>,
}

impl ShuntRailSpec {
    /// Instantaneous rail power in microwatts (`uW`).
    /// Note: `inN_input` (`mV`) * `currN_input` (`mA`) = exact integer `uW` (`10^-3 V * 10^-3 A`).
    pub fn read_power_uw(&self) -> Result<u64, MeterError> {
        if let Some(p) = &self.power_uw_path {
            let s = std::fs::read_to_string(p)
                .map_err(|e| MeterError::Read("hwmon_shunt", format!("{}: {e}", p.display())))?;
            let uw: i64 = s
                .trim()
                .parse()
                .map_err(|e| MeterError::Read("hwmon_shunt", format!("{}: {e}", p.display())))?;
            return Ok(uw.max(0) as u64);
        }
        let vp = self
            .voltage_mv_path
            .as_ref()
            .ok_or_else(|| MeterError::Read("hwmon_shunt", "missing voltage_mv_path".into()))?;
        let cp = self
            .current_ma_path
            .as_ref()
            .ok_or_else(|| MeterError::Read("hwmon_shunt", "missing current_ma_path".into()))?;
        let mv: i64 = std::fs::read_to_string(vp)
            .map_err(|e| MeterError::Read("hwmon_shunt", format!("{}: {e}", vp.display())))?
            .trim()
            .parse()
            .map_err(|e| MeterError::Read("hwmon_shunt", format!("{}: {e}", vp.display())))?;
        let ma: i64 = std::fs::read_to_string(cp)
            .map_err(|e| MeterError::Read("hwmon_shunt", format!("{}: {e}", cp.display())))?
            .trim()
            .parse()
            .map_err(|e| MeterError::Read("hwmon_shunt", format!("{}: {e}", cp.display())))?;
        Ok((mv.max(0) as u64).saturating_mul(ma.max(0) as u64))
    }
}

/// Discover non-overlapping module DC shunt rails (`ina3221`) and optional whole-carrier DC
/// input shunt (`ina238`) under a Linux `hwmon` root (default `/sys/class/hwmon`).
pub fn discover_hwmon_shunts(
    hwmon_root: &Path,
) -> Result<(Vec<ShuntRailSpec>, Vec<ShuntRailSpec>), MeterError> {
    let rd = std::fs::read_dir(hwmon_root).map_err(|e| {
        MeterError::Unsupported("hwmon_shunt", format!("{}: {e}", hwmon_root.display()))
    })?;
    let mut dirs: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    dirs.sort();

    let mut ina3221_rails = Vec::new();
    let mut ina238_rails = Vec::new();

    for d in dirs {
        let chip = std::fs::read_to_string(d.join("name"))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        let hwmon_dir = d
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();

        if chip == "ina3221" {
            // Channels 1..=3 are the three physical sense resistors on TI INA3221
            // (channel 7 on Linux ina3221 driver is "sum of shunt voltages" — skip to avoid overlap).
            for ch in 1..=3 {
                let v_path = d.join(format!("in{ch}_input"));
                let c_path = d.join(format!("curr{ch}_input"));
                if v_path.exists() && c_path.exists() {
                    let lbl = std::fs::read_to_string(d.join(format!("in{ch}_label")))
                        .map(|s| s.trim().to_string())
                        .unwrap_or_else(|_| format!("ch{ch}"));
                    if lbl.to_ascii_lowercase().contains("sum") {
                        continue;
                    }
                    ina3221_rails.push(ShuntRailSpec {
                        chip: chip.clone(),
                        hwmon_dir: hwmon_dir.clone(),
                        label: lbl,
                        power_uw_path: None,
                        voltage_mv_path: Some(v_path),
                        current_ma_path: Some(c_path),
                    });
                }
            }
        } else if chip == "ina238" || chip == "ina226" || chip == "ina219" {
            let p_path = d.join("power1_input");
            let v_path = d.join("in1_input");
            let c_path = d.join("curr1_input");
            if p_path.exists() {
                ina238_rails.push(ShuntRailSpec {
                    chip: chip.clone(),
                    hwmon_dir: hwmon_dir.clone(),
                    label: "VIN_CARRIER_TOTAL".to_string(),
                    power_uw_path: Some(p_path),
                    voltage_mv_path: v_path.exists().then_some(v_path),
                    current_ma_path: c_path.exists().then_some(c_path),
                });
            } else if v_path.exists() && c_path.exists() {
                ina238_rails.push(ShuntRailSpec {
                    chip: chip.clone(),
                    hwmon_dir: hwmon_dir.clone(),
                    label: "VIN_CARRIER_TOTAL".to_string(),
                    power_uw_path: None,
                    voltage_mv_path: Some(v_path),
                    current_ma_path: Some(c_path),
                });
            }
        }
    }

    if ina3221_rails.is_empty() && ina238_rails.is_empty() {
        return Err(MeterError::Unsupported(
            "hwmon_shunt",
            format!("no ina3221/ina238 shunt monitors under {}", hwmon_root.display()),
        ));
    }
    Ok((ina3221_rails, ina238_rails))
}

/// Physical Linux `hwmon` DC shunt meter implementing `rce_energy::meter::Meter` via monotonic
/// trapezoidal power integration (`0.5 * (P_prev + P_curr) * dt`).
/// Prefers non-overlapping module rails (`ina3221`) when present, else `ina238` carrier shunt.
pub struct HwmonShuntMeter {
    source_tag: &'static str,
    rails: Vec<ShuntRailSpec>,
    carrier_rails: Vec<ShuntRailSpec>,
    last_instant: Instant,
    last_power_uw: u64,
    cumulative_joules: f64,
}

impl HwmonShuntMeter {
    pub fn open() -> Result<Self, MeterError> {
        Self::open_at(Path::new("/sys/class/hwmon"))
    }

    pub fn open_at(hwmon_root: &Path) -> Result<Self, MeterError> {
        let (ina3221, ina238) = discover_hwmon_shunts(hwmon_root)?;
        let (source_tag, rails, carrier_rails) = if !ina3221.is_empty() {
            ("ina3221", ina3221, ina238)
        } else {
            ("ina238", ina238, Vec::new())
        };
        let mut init_uw = 0u64;
        for r in &rails {
            init_uw = init_uw.saturating_add(r.read_power_uw()?);
        }
        Ok(Self {
            source_tag,
            rails,
            carrier_rails,
            last_instant: Instant::now(),
            last_power_uw: init_uw,
            cumulative_joules: 0.0,
        })
    }

    pub fn rails(&self) -> &[ShuntRailSpec] {
        &self.rails
    }

    pub fn carrier_rails(&self) -> &[ShuntRailSpec] {
        &self.carrier_rails
    }

    pub fn read_instant_module_uw(&self) -> Result<(u64, Vec<(String, u64)>), MeterError> {
        let mut sum = 0u64;
        let mut per_rail = Vec::with_capacity(self.rails.len());
        for r in &self.rails {
            let uw = r.read_power_uw()?;
            sum = sum.saturating_add(uw);
            per_rail.push((r.label.clone(), uw));
        }
        Ok((sum, per_rail))
    }

    pub fn read_instant_carrier_uw(&self) -> Result<Option<u64>, MeterError> {
        if self.carrier_rails.is_empty() {
            return Ok(None);
        }
        let mut sum = 0u64;
        for r in &self.carrier_rails {
            sum = sum.saturating_add(r.read_power_uw()?);
        }
        Ok(Some(sum))
    }
}

impl Meter for HwmonShuntMeter {
    fn source(&self) -> &'static str {
        self.source_tag
    }

    fn sample(&mut self) -> Result<Sample, MeterError> {
        let now = Instant::now();
        let dt_s = now.duration_since(self.last_instant).as_secs_f64();
        let (curr_uw, _) = self.read_instant_module_uw()?;
        let mean_w = 0.5 * ((self.last_power_uw as f64) + (curr_uw as f64)) * 1e-6;
        self.cumulative_joules += mean_w * dt_s;
        self.last_instant = now;
        self.last_power_uw = curr_uw;
        Ok(Sample {
            t_ns: now_ns(),
            joules: self.cumulative_joules,
        })
    }
}

/// Complete Falsifier-6-gated physical DC shunt receipt for a workload batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShuntWindowReceipt {
    pub workload: String,
    pub evidence_class: EnergyEvidenceClass,
    pub primary_shunt: String,
    pub acts: usize,
    pub window_ms: f64,
    pub samples_collected: usize,
    pub pre_idle_module_uw: f64,
    pub post_idle_module_uw: f64,
    pub idle_drift_pct: f64,
    pub falsifier6_pass: bool,
    pub gross_module_uj: u64,
    pub net_dynamic_module_uj: u64,
    pub gross_module_uj_per_act: f64,
    pub net_dynamic_uj_per_act: f64,
    pub per_rail_mean_uw: Vec<(String, u64)>,
    /// Separate whole-carrier DC input shunt (`TI INA238`) if present; never added to `ina3221`.
    pub carrier_ina238_gross_uj: Option<u64>,
    pub carrier_ina238_mean_uw: Option<u64>,
}

fn measure_idle_mean_uw(rails: &[ShuntRailSpec], idle_dur: Duration) -> Result<f64, MeterError> {
    let start = Instant::now();
    let mut sum_uw = 0.0f64;
    let mut n = 0usize;
    while start.elapsed() < idle_dur || n < 4 {
        let mut p = 0u64;
        for r in rails {
            p = p.saturating_add(r.read_power_uw()?);
        }
        sum_uw += p as f64;
        n += 1;
        if idle_dur >= Duration::from_millis(4) {
            std::thread::sleep(Duration::from_millis(2));
        } else {
            break;
        }
    }
    Ok(sum_uw / (n.max(1) as f64))
}

/// Measure `acts` repetitions of `f` against physical `hwmon` DC shunts with a `1 kHz` sampling
/// thread and pre/post idle baseline brackets (`Falsifier 6 <= 5.0%` thermal drift check).
pub fn measure_shunt_window<F: FnMut()>(
    hwmon_root: &Path,
    workload: &str,
    acts: usize,
    idle_dur: Duration,
    f: F,
) -> Result<ShuntWindowReceipt, MeterError> {
    measure_shunt_window_settled(hwmon_root, workload, acts, Duration::ZERO, idle_dur, f)
}

/// Like [`measure_shunt_window`], with an explicit DVFS governor settle delay (`cooldown_dur`)
/// before sampling `pre_idle` and after workload completion before sampling `post_idle` so
/// transient `schedutil` frequency tails do not contaminate the steady-state `Falsifier 6` gate.
pub fn measure_shunt_window_settled<F: FnMut()>(
    hwmon_root: &Path,
    workload: &str,
    acts: usize,
    cooldown_dur: Duration,
    idle_dur: Duration,
    mut f: F,
) -> Result<ShuntWindowReceipt, MeterError> {
    if acts == 0 {
        return Err(MeterError::Read("hwmon_shunt", "acts must be positive".into()));
    }
    let meter = HwmonShuntMeter::open_at(hwmon_root)?;
    let primary_shunt = meter.source().to_string();
    let rails = meter.rails().to_vec();
    let carrier_rails = meter.carrier_rails().to_vec();

    if !cooldown_dur.is_zero() {
        std::thread::sleep(cooldown_dur);
    }
    let pre_idle_uw = measure_idle_mean_uw(&rails, idle_dur)?;

    let stop = Arc::new(AtomicBool::new(false));
    let trace: Arc<Mutex<Vec<(f64, Vec<u64>, Option<u64>)>>> = Arc::new(Mutex::new(Vec::with_capacity(512)));

    let t0 = Instant::now();
    // Initial sample at t = 0
    {
        let mut rv = Vec::with_capacity(rails.len());
        for r in &rails {
            rv.push(r.read_power_uw()?);
        }
        let cv = if carrier_rails.is_empty() {
            None
        } else {
            let mut cs = 0u64;
            for c in &carrier_rails {
                cs = cs.saturating_add(c.read_power_uw()?);
            }
            Some(cs)
        };
        trace.lock().unwrap().push((0.0, rv, cv));
    }

    let stop_bg = Arc::clone(&stop);
    let trace_bg = Arc::clone(&trace);
    let rails_bg = rails.clone();
    let carrier_bg = carrier_rails.clone();
    let poller = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(1));
            let dt = t0.elapsed().as_secs_f64();
            let mut ok = true;
            let mut rv = Vec::with_capacity(rails_bg.len());
            for r in &rails_bg {
                match r.read_power_uw() {
                    Ok(v) => rv.push(v),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let cv = if carrier_bg.is_empty() {
                None
            } else {
                let mut cs = 0u64;
                for c in &carrier_bg {
                    if let Ok(v) = c.read_power_uw() {
                        cs = cs.saturating_add(v);
                    }
                }
                Some(cs)
            };
            trace_bg.lock().unwrap().push((dt, rv, cv));
        }
    });

    for _ in 0..acts {
        f();
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    stop.store(true, Ordering::Relaxed);
    let _ = poller.join();

    // Final sample right at workload end
    {
        let mut rv = Vec::with_capacity(rails.len());
        for r in &rails {
            rv.push(r.read_power_uw()?);
        }
        let cv = if carrier_rails.is_empty() {
            None
        } else {
            let mut cs = 0u64;
            for c in &carrier_rails {
                cs = cs.saturating_add(c.read_power_uw()?);
            }
            Some(cs)
        };
        trace.lock().unwrap().push((elapsed_s, rv, cv));
    }

    if !cooldown_dur.is_zero() {
        std::thread::sleep(cooldown_dur);
    }
    let post_idle_uw = measure_idle_mean_uw(&rails, idle_dur)?;
    let mean_idle_uw = 0.5 * (pre_idle_uw + post_idle_uw);
    let idle_drift_pct = 100.0 * (post_idle_uw - pre_idle_uw).abs() / pre_idle_uw.max(1.0);
    let falsifier6_pass = idle_drift_pct <= 5.0;

    let mut pts = trace.lock().unwrap().clone();
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut gross_module_j = 0.0f64;
    let mut carrier_j = 0.0f64;
    let mut has_carrier = false;
    let mut rail_acc = vec![0.0f64; rails.len()];

    for pair in pts.windows(2) {
        let dt = (pair[1].0 - pair[0].0).max(0.0);
        let p0: u64 = pair[0].1.iter().sum();
        let p1: u64 = pair[1].1.iter().sum();
        gross_module_j += 0.5 * ((p0 as f64) + (p1 as f64)) * 1e-6 * dt;
        for (idx, acc) in rail_acc.iter_mut().enumerate() {
            let r0 = *pair[0].1.get(idx).unwrap_or(&0) as f64;
            let r1 = *pair[1].1.get(idx).unwrap_or(&0) as f64;
            *acc += 0.5 * (r0 + r1) * dt;
        }
        if let (Some(c0), Some(c1)) = (pair[0].2, pair[1].2) {
            has_carrier = true;
            carrier_j += 0.5 * ((c0 as f64) + (c1 as f64)) * 1e-6 * dt;
        }
    }

    let total_dt = pts.last().map(|x| x.0).unwrap_or(elapsed_s).max(1e-9);
    let gross_module_uj = (gross_module_j * 1e6).round() as u64;
    let idle_uj = mean_idle_uw * total_dt;
    let net_dynamic_uj = ((gross_module_j * 1e6) - idle_uj).max(0.0).round() as u64;

    let per_rail_mean_uw: Vec<(String, u64)> = rails
        .iter()
        .enumerate()
        .map(|(i, r)| (r.label.clone(), (rail_acc[i] / total_dt).round() as u64))
        .collect();

    let (carrier_gross_uj, carrier_mean_uw) = if has_carrier {
        let cuj = (carrier_j * 1e6).round() as u64;
        let cuw = (carrier_j * 1e6 / total_dt).round() as u64;
        (Some(cuj), Some(cuw))
    } else {
        (None, None)
    };

    Ok(ShuntWindowReceipt {
        workload: workload.to_string(),
        evidence_class: EnergyEvidenceClass::MeasuredShunt,
        primary_shunt,
        acts,
        window_ms: total_dt * 1e3,
        samples_collected: pts.len(),
        pre_idle_module_uw: pre_idle_uw,
        post_idle_module_uw: post_idle_uw,
        idle_drift_pct,
        falsifier6_pass,
        gross_module_uj,
        net_dynamic_module_uj: net_dynamic_uj,
        gross_module_uj_per_act: (gross_module_j * 1e6) / (acts as f64),
        net_dynamic_uj_per_act: (net_dynamic_uj as f64) / (acts as f64),
        per_rail_mean_uw,
        carrier_ina238_gross_uj: carrier_gross_uj,
        carrier_ina238_mean_uw: carrier_mean_uw,
    })
}

/// A hardware energy meter for the catalog, carrying its exact D.11 `EnergyEvidenceClass`.
pub struct EnergyMeter {
    meter: Box<dyn Meter>,
    evidence_class: EnergyEvidenceClass,
}

impl EnergyMeter {
    /// Open the platform meter:
    /// - macOS: `IoReportPackageMeter` (`ReportedCounter`, `"ioreport"`)
    /// - Linux: physical DC shunt `HwmonShuntMeter` (`MeasuredShunt`, `"ina3221"` / `"ina238"`)
    ///   when present (e.g. NVIDIA Jetson AGX Thor), otherwise `RaplMeter` (`ReportedCounter`, `"rapl"`).
    pub fn open() -> Result<Self, MeterError> {
        #[cfg(target_os = "macos")]
        {
            let meter: Box<dyn Meter> =
                Box::new(rce_energy::ioreport::IoReportPackageMeter::open()?);
            Ok(EnergyMeter {
                meter,
                evidence_class: EnergyEvidenceClass::ReportedCounter,
            })
        }
        #[cfg(target_os = "linux")]
        {
            if let Ok(shunt) = HwmonShuntMeter::open() {
                return Ok(EnergyMeter {
                    meter: Box::new(shunt),
                    evidence_class: EnergyEvidenceClass::MeasuredShunt,
                });
            }
            let meter: Box<dyn Meter> = Box::new(rce_energy::meter::RaplMeter::open()?);
            Ok(EnergyMeter {
                meter,
                evidence_class: EnergyEvidenceClass::ReportedCounter,
            })
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            Err(MeterError::Unsupported(
                "energy",
                "no meter on this platform".into(),
            ))
        }
    }

    /// Open specifically from a Linux `hwmon` shunt directory (for hardware shunt tests).
    pub fn open_hwmon_shunt_at(hwmon_root: &Path) -> Result<Self, MeterError> {
        let shunt = HwmonShuntMeter::open_at(hwmon_root)?;
        Ok(EnergyMeter {
            meter: Box::new(shunt),
            evidence_class: EnergyEvidenceClass::MeasuredShunt,
        })
    }

    /// The meter source tag (names the sensor/counter in the receipt's provenance).
    pub fn source(&self) -> &'static str {
        self.meter.source()
    }

    /// D.11 evidence class (`MeasuredShunt` for physical shunts vs `ReportedCounter` for RAPL/IOReport).
    pub fn evidence_class(&self) -> EnergyEvidenceClass {
        self.evidence_class
    }

    /// Microjoules drawn while running `f`, from cumulative counter or shunt integral delta. `f` runs
    /// whether or not the meter can be read.
    pub fn measure<F: FnOnce()>(&mut self, f: F) -> Result<u64, MeterError> {
        let before = self.baseline();
        f();
        let joules = self.meter.sample()?.joules - before?.joules;
        Ok((joules.max(0.0) * 1e6) as u64)
    }

    /// A sample to count from. Counters are updated now and then (IOReport's, several times a
    /// second), so soon after the last reading one may not have moved yet: wait until it does.
    fn baseline(&mut self) -> Result<Sample, MeterError> {
        for _ in 0..6 {
            match self.meter.sample() {
                Err(MeterError::Stale(..)) => std::thread::sleep(Duration::from_millis(50)),
                read => return read,
            }
        }
        self.meter.sample()
    }

    /// Provenance-typed microjoule measurement (`TypedJoules`).
    pub fn measure_typed<F: FnOnce()>(&mut self, f: F) -> Result<TypedJoules, MeterError> {
        let uj = self.measure(f)?;
        Ok(TypedJoules::new(self.evidence_class, uj, self.source()))
    }

    /// Measure `n` repetitions of `f` and return the mean microjoules per act. Like
    /// [`EnergyMeter::measure`], this runs `f` whether or not the meter can be read.
    pub fn measure_mean<F: FnMut()>(&mut self, n: usize, mut f: F) -> Result<u64, MeterError> {
        if n == 0 {
            return Err(MeterError::Read("energy", "n must be positive".into()));
        }
        let total = self.measure(|| (0..n).for_each(|_| f()))?;
        Ok((total as f64 / n as f64) as u64)
    }
}

#[cfg(test)]
mod meter_tests {
    use super::*;

    /// A meter that answers from a list, then fails.
    struct Scripted(std::vec::IntoIter<Option<f64>>);

    impl Meter for Scripted {
        fn source(&self) -> &'static str {
            "scripted"
        }
        fn sample(&mut self) -> Result<Sample, MeterError> {
            match self.0.next() {
                Some(Some(joules)) => Ok(Sample { t_ns: 0, joules }),
                Some(None) => Err(MeterError::Stale("scripted", "not yet".into())),
                None => Err(MeterError::Read("scripted", "gone".into())),
            }
        }
    }

    fn meter(answers: &[Option<f64>]) -> EnergyMeter {
        EnergyMeter {
            meter: Box::new(Scripted(answers.to_vec().into_iter())),
            evidence_class: EnergyEvidenceClass::ReportedCounter,
        }
    }

    #[test]
    fn counts_the_window() {
        let mut runs = 0;
        assert_eq!(meter(&[Some(1.0), Some(1.5)]).measure(|| runs += 1).unwrap(), 500_000);
        let mean = meter(&[Some(1.0), Some(1.5)]).measure_mean(5, || runs += 1);
        assert_eq!((mean.unwrap(), runs), (100_000, 6));
    }

    #[test]
    fn waits_for_a_counter_that_has_not_moved_since_the_last_window() {
        let mut runs = 0;
        let uj = meter(&[None, None, Some(2.0), Some(2.25)]).measure(|| runs += 1);
        assert_eq!((uj.unwrap(), runs), (250_000, 1));
    }

    #[test]
    fn the_work_is_done_even_when_it_cannot_be_measured() {
        for answers in [&[][..], &[Some(1.0)], &[Some(1.0), None], &[None; 9]] {
            let mut runs = 0;
            assert!(meter(answers).measure(|| runs += 1).is_err());
            assert_eq!(runs, 1, "{answers:?}");
            assert!(meter(answers).measure_mean(3, || runs += 1).is_err());
            assert_eq!(runs, 4, "{answers:?}");
        }
    }
}
