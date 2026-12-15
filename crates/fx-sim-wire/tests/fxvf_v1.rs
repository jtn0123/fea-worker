//! `FXVF` v1 volumetric section-cut field: exact little-endian layout, round trip and hostile
//! input refusal (Phase 5C).

use fx_sim_wire::*;

/// Two tetrahedra sharing a face (5 nodes) with two nodal fields.
fn sample() -> WireVolumeField {
    WireVolumeField {
        positions_m: vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01], [0.01, 0.01, 0.01]],
        displacements_m: vec![[0.0; 3], [1e-6, 0.0, 0.0], [0.0, 2e-6, 0.0], [0.0, 0.0, 3e-6], [1e-6, 1e-6, 1e-6]],
        tet_corners: vec![[0, 1, 2, 3], [1, 2, 3, 4]],
        fields: vec![
            WireVolumeScalar { name: "von_mises_avg".into(), values: vec![1e6, 2e6, 3e6, 4e6, 5e6] },
            WireVolumeScalar { name: "fatigue_log_life".into(), values: vec![9.0, 8.5, 7.0, 6.25, 5.0] },
        ],
    }
}

fn le_u32(bytes: &[u8], at: usize) -> u32 {
    let mut w = [0u8; 4];
    w.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(w)
}

#[test]
fn fxvf_layout_is_exact_and_round_trips() {
    let field = sample();
    let bytes = field.to_bytes().expect("encode");
    assert_eq!(&bytes[0..4], b"FXVF");
    assert_eq!([le_u32(&bytes, 4), le_u32(&bytes, 8), le_u32(&bytes, 12), le_u32(&bytes, 16)], [1, 5, 2, 2]);
    // header + positions + displacements + tets + 2 × (name length + name + values)
    let expected = 20 + 5 * 12 + 5 * 12 + 2 * 16 + (4 + 13 + 5 * 4) + (4 + 16 + 5 * 4);
    assert_eq!(bytes.len(), expected);
    // The first tetrahedron's corners right after the two vec3 blocks.
    let tets = 20 + 5 * 24;
    assert_eq!([le_u32(&bytes, tets), le_u32(&bytes, tets + 4), le_u32(&bytes, tets + 8), le_u32(&bytes, tets + 12)], [0, 1, 2, 3]);
    let decoded = WireVolumeField::from_bytes(&bytes).expect("decode");
    assert_eq!(decoded, field);
    assert_eq!(decoded.to_bytes().expect("re-encode"), bytes);
    assert_eq!(decoded.field("fatigue_log_life").map(|f| f.values[4]), Some(5.0));
    assert!(decoded.field("missing").is_none());
}

#[test]
fn fxvf_empty_field_round_trips() {
    let empty = WireVolumeField { positions_m: Vec::new(), displacements_m: Vec::new(), tet_corners: Vec::new(), fields: Vec::new() };
    let bytes = empty.to_bytes().expect("encode");
    assert_eq!(bytes.len(), 20);
    assert_eq!(WireVolumeField::from_bytes(&bytes).expect("decode"), empty);
}

#[test]
fn fxvf_encoder_refuses_inconsistent_fields() {
    let mut bad = sample();
    bad.tet_corners.push([0, 1, 2, 5]);
    assert!(bad.to_bytes().is_err(), "corner index past the nodes");
    let mut bad = sample();
    bad.displacements_m.pop();
    assert!(bad.to_bytes().is_err(), "displacement count");
    let mut bad = sample();
    bad.fields[1].values.push(1.0);
    assert!(bad.to_bytes().is_err(), "field value count");
    let mut bad = sample();
    bad.fields[0].name = "x".repeat(MAX_SURFACE_STRING_BYTES + 1);
    assert!(bad.to_bytes().is_err(), "field name length");
}

#[test]
fn fxvf_decoder_refuses_hostile_input_without_panicking() {
    let good = sample().to_bytes().expect("encode");
    let patch = |at: usize, v: u32| {
        let mut b = good.clone();
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        b
    };
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("short header", good[..19].to_vec()),
        ("bad magic", {
            let mut b = good.clone();
            b[0] = b'X';
            b
        }),
        ("version 2", patch(4, 2)),
        ("too many nodes", patch(8, (MAX_VOLUME_NODES + 1) as u32)),
        ("too many tets", patch(12, (MAX_VOLUME_TETS + 1) as u32)),
        ("too many fields", patch(16, (MAX_VOLUME_FIELDS + 1) as u32)),
        ("huge node count", patch(8, u32::MAX)),
        ("declared nodes past the end", patch(8, MAX_VOLUME_NODES as u32)),
        ("declared tets past the end", patch(12, MAX_VOLUME_TETS as u32)),
        ("corner out of range", patch(20 + 5 * 24 + 12, 5)),
        ("huge field name", patch(20 + 5 * 24 + 2 * 16, u32::MAX)),
        ("truncated", good[..good.len() - 1].to_vec()),
        ("trailing byte", {
            let mut b = good.clone();
            b.push(0);
            b
        }),
        ("invalid utf-8 name", {
            let mut b = good.clone();
            b[20 + 5 * 24 + 2 * 16 + 4] = 0xFF;
            b
        }),
    ];
    for (what, bytes) in cases {
        assert!(WireVolumeField::from_bytes(&bytes).is_err(), "{what} must be refused");
    }
    // Every truncation of a valid blob is refused, never a panic.
    for n in 0..good.len() {
        assert!(WireVolumeField::from_bytes(&good[..n]).is_err(), "truncated at {n}");
    }
}
