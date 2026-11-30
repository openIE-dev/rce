//! measured_j & reported_j: hardware meters measure real joules with strict D.11
//! evidence separation (`MeasuredShunt ⊥ ReportedCounter ⊥ ModelledEst ⊥ Unmetered`).

use std::time::Duration;

use competence_catalog::energy::{
    measure_shunt_window, EnergyEvidenceClass, EnergyMeter, TypedJoules,
};

#[test]
fn meter_measures_or_honestly_reports_none() {
    match EnergyMeter::open() {
        Ok(mut m) => {
            let r = m.measure_mean(20, || {
                std::hint::black_box((0..50_000).sum::<u64>());
            });
            assert!(r.is_ok(), "a working meter must measure: {r:?}");
            println!(
                "meter {} ({}) measured {} µJ/act over 20 acts",
                m.source(),
                m.evidence_class().as_tag(),
                r.unwrap()
            );
        }
        Err(e) => {
            println!("no hardware meter here (cost stays Modelled): {e}");
        }
    }
}

#[test]
fn zero_acts_is_refused() {
    if let Ok(mut m) = EnergyMeter::open() {
        assert!(m.measure_mean(0, || {}).is_err(), "n=0 must not yield a reading");
    }
}

#[test]
fn cross_class_joule_addition_is_refused() {
    let shunt = TypedJoules::new(EnergyEvidenceClass::MeasuredShunt, 1200, "ina3221");
    let rapl = TypedJoules::new(EnergyEvidenceClass::ReportedCounter, 950, "rapl");
    let est = TypedJoules::new(EnergyEvidenceClass::ModelledEst, 1, "lut-floor");

    assert!(shunt.checked_add(&rapl).is_err(), "measured_j + reported_j must fail");
    assert!(shunt.checked_add(&est).is_err(), "measured_j + est_j must fail");
    assert!(rapl.checked_add(&est).is_err(), "reported_j + est_j must fail");

    let s2 = TypedJoules::new(EnergyEvidenceClass::MeasuredShunt, 300, "ina3221");
    let sum = shunt.checked_add(&s2).unwrap();
    assert_eq!(sum.microjoules, 1500);
    assert_eq!(sum.class, EnergyEvidenceClass::MeasuredShunt);
}

#[test]
fn ina3221_and_ina238_shunt_harness_integrates_without_double_counting() {
    let tmp = std::env::temp_dir().join(format!("rce_hwmon_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let h5 = tmp.join("hwmon5");
    let h6 = tmp.join("hwmon6");
    std::fs::create_dir_all(&h5).unwrap();
    std::fs::create_dir_all(&h6).unwrap();

    // Synthetic Jetson AGX Thor INA3221 (VDD_GPU=0W, VDD_CPU_SOC_MSS=12W, VIN_SYS_5V0=6W -> 18W)
    // plus channel 7 "sum of shunt voltages" (must be skipped!) and INA238 carrier (28W, separate!)
    std::fs::write(h5.join("name"), "ina3221\n").unwrap();
    std::fs::write(h5.join("in1_label"), "VDD_GPU\n").unwrap();
    std::fs::write(h5.join("in1_input"), "20000\n").unwrap();
    std::fs::write(h5.join("curr1_input"), "0\n").unwrap();
    std::fs::write(h5.join("in2_label"), "VDD_CPU_SOC_MSS\n").unwrap();
    std::fs::write(h5.join("in2_input"), "20000\n").unwrap();
    std::fs::write(h5.join("curr2_input"), "600\n").unwrap(); // 12,000,000 uW
    std::fs::write(h5.join("in3_label"), "VIN_SYS_5V0\n").unwrap();
    std::fs::write(h5.join("in3_input"), "5000\n").unwrap();
    std::fs::write(h5.join("curr3_input"), "1200\n").unwrap(); // 6,000,000 uW -> sum = 18,000,000 uW
    std::fs::write(h5.join("in7_label"), "sum of shunt voltages\n").unwrap();
    std::fs::write(h5.join("in7_input"), "1160\n").unwrap();

    std::fs::write(h6.join("name"), "ina238\n").unwrap();
    std::fs::write(h6.join("in1_input"), "28000\n").unwrap();
    std::fs::write(h6.join("curr1_input"), "1000\n").unwrap();
    std::fs::write(h6.join("power1_input"), "28000000\n").unwrap();

    let rec = measure_shunt_window(&tmp, "synthetic-thor-window", 5, Duration::from_millis(8), || {
        std::thread::sleep(Duration::from_millis(4));
    })
    .unwrap();
    let _ = std::fs::remove_dir_all(&tmp);

    assert_eq!(rec.evidence_class, EnergyEvidenceClass::MeasuredShunt);
    assert_eq!(rec.primary_shunt, "ina3221");
    assert_eq!(rec.per_rail_mean_uw.len(), 3);
    assert!((rec.pre_idle_module_uw - 18_000_000.0).abs() < 1.0);
    assert!(rec.falsifier6_pass);
    assert!(rec.gross_module_uj > 250_000, "expected >250 mJ over ~20ms at 18W, got {}", rec.gross_module_uj);
    // Carrier INA238 is reported separately (~28W), NOT added into gross_module_uj!
    assert_eq!(rec.carrier_ina238_mean_uw, Some(28_000_000));
    assert!(rec.carrier_ina238_gross_uj.unwrap() > rec.gross_module_uj);
}
