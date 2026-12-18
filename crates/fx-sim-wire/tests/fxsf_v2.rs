//! `FXSF` v2 and v3 golden binaries: SolidCraft (`fx-fea-types`) decodes and re-encodes these
//! bytes exactly. A field without frame values still writes v2 byte for byte; one whose frames
//! carry a value or a sample index writes v3.
//!
//! Regenerate after an intentional format change with
//! `FX_UPDATE_GOLDEN=1 cargo test -p fx-sim-wire --test fxsf_v2`.

use fx_sim_wire::*;

const GOLDEN_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fxsf_v2_golden.bin");
const GOLDEN_V3_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fxsf_v3_golden.bin");

/// A unit tetrahedron surface (4 vertices, 4 triangles, 2 CAD faces, 6 edges) with a static frame
/// carrying a node field and a triangle-corner field, plus a second (modal-style) frame.
fn golden_field() -> WireSurfaceField {
    let positions_m = vec![[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]];
    let tri_indices = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
    let corner = |base: f32| (0..12).map(|i| base + i as f32 * 0.25e6).collect::<Vec<f32>>();
    WireSurfaceField {
        positions_m,
        tri_indices,
        tri_face: vec![0, 1, 1, 0],
        face_names: vec!["Face_Base".into(), "Face_Ø_Slope".into()],
        element_edges: vec![[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
        frames: vec![
            SurfaceFrame {
                label: "Static".into(),
                displacements_m: vec![[0.0, 0.0, 0.0], [5e-6, 0.0, 0.0], [0.0, -1.5e-6, 0.0], [0.0, 0.0, 2.5e-7]],
                max_displacement_m: 5e-6,
                fields: vec![
                    NamedScalarField {
                        name: "von_mises_avg".into(),
                        unit: "Pa".into(),
                        location: FieldLocation::Node,
                        min_val: 1.0e6,
                        max_val: 10.0e6,
                        values: vec![10.0e6, 7.5e6, 2.5e6, 1.0e6],
                    },
                    NamedScalarField {
                        name: "von_mises_unavg".into(),
                        unit: "Pa".into(),
                        location: FieldLocation::TriangleCorner,
                        min_val: 1.0e6,
                        max_val: 3.75e6,
                        values: corner(1.0e6),
                    },
                ],
                value: None,
                sample_index: None,
            },
            SurfaceFrame {
                label: "Mode 1".into(),
                displacements_m: vec![[0.0, 0.0, 1.0]; 4],
                max_displacement_m: 1.0,
                fields: Vec::new(),
                value: None,
                sample_index: None,
            },
        ],
    }
}

fn golden_bytes() -> Vec<u8> {
    golden_field().to_bytes().expect("golden field encodes")
}

/// The v2 golden with frame identities: frame 0 (`Static`) has none, frame 1 a value and a
/// sample index (a harmonic frame at 100.04 Hz, sweep point 3, labelled as the rounded text a
/// close sweep used to collide on).
fn golden_field_v3() -> WireSurfaceField {
    let mut f = golden_field();
    f.frames[1].label = "100.04 Hz".into();
    f.frames[1].value = Some(100.04);
    f.frames[1].sample_index = Some(3);
    f
}

fn golden_v3_bytes() -> Vec<u8> {
    golden_field_v3().to_bytes().expect("golden v3 field encodes")
}

/// Byte offset of frame `label`'s flags byte in `bytes` (right after the length-prefixed label).
fn flags_offset(bytes: &[u8], label: &str) -> usize {
    let mut prefixed = (label.len() as u32).to_le_bytes().to_vec();
    prefixed.extend_from_slice(label.as_bytes());
    find(bytes, &prefixed) + prefixed.len()
}

fn put_u32(bytes: &mut [u8], off: usize, v: u32) {
    bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn find(bytes: &[u8], needle: &[u8]) -> usize {
    bytes.windows(needle.len()).position(|w| w == needle).expect("needle present")
}

#[test]
fn golden_binary_round_trips_byte_for_byte() {
    let expected = golden_bytes();
    if std::env::var_os("FX_UPDATE_GOLDEN").is_some() {
        std::fs::write(GOLDEN_PATH, &expected).expect("write golden");
    }
    let on_disk = std::fs::read(GOLDEN_PATH).expect("golden fixture exists");
    assert_eq!(on_disk, expected, "encoder output drifted from the frozen FXSF v2 golden");
    let decoded = WireSurfaceField::from_bytes(&on_disk).expect("golden decodes");
    assert_eq!(decoded, golden_field());
    assert_eq!(decoded.to_bytes().expect("re-encode"), on_disk);
}

#[test]
fn golden_header_has_the_frozen_layout() {
    let b = std::fs::read(GOLDEN_PATH).expect("golden fixture exists");
    let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    assert_eq!(&b[0..4], b"FXSF");
    assert_eq!(u32_at(4), 2, "version");
    assert_eq!(u32_at(8), 4, "nv");
    assert_eq!(u32_at(12), 4, "nt");
    assert_eq!(u32_at(16), 6, "ne");
    assert_eq!(u32_at(20), 2, "nf");
    assert_eq!(u32_at(24), 2, "nframes");
    // positions, triangles, triangle faces and edges follow the header in that order.
    let tris = 28 + 4 * 12;
    assert_eq!(u32_at(tris), 0);
    assert_eq!(u32_at(tris + 4), 2);
    let tri_face = tris + 4 * 12;
    assert_eq!([u32_at(tri_face), u32_at(tri_face + 4), u32_at(tri_face + 8)], [0, 1, 1]);
    let edges = tri_face + 4 * 4;
    assert_eq!([u32_at(edges), u32_at(edges + 4)], [0, 1]);
    let names = edges + 6 * 8;
    assert_eq!(u32_at(names), 9);
    assert_eq!(&b[names + 4..names + 13], b"Face_Base");
    // The location byte of the triangle-corner field is 1.
    let unavg = find(&b, b"von_mises_unavg");
    let loc = unavg + "von_mises_unavg".len() + 4 + 2;
    assert_eq!(b[loc], 1);
}

#[test]
fn helpers_read_frame_zero() {
    let f = golden_field();
    assert_eq!(f.frame0().map(|f| f.label.as_str()), Some("Static"));
    assert_eq!(f.max_von_mises_pa(), 10.0e6);
    assert_eq!(f.min_von_mises_pa(), 1.0e6);
    assert_eq!(f.max_displacement_m(), 5e-6);
    assert_eq!(f.displacements_m().len(), 4);
    assert_eq!(f.field(0, "von_mises_unavg").map(|x| x.location), Some(FieldLocation::TriangleCorner));
    assert!(f.field(1, "von_mises_avg").is_none());
    assert!(f.field(7, "von_mises_avg").is_none());

    let empty = WireSurfaceField {
        positions_m: Vec::new(),
        tri_indices: Vec::new(),
        tri_face: Vec::new(),
        face_names: Vec::new(),
        element_edges: Vec::new(),
        frames: Vec::new(),
    };
    assert_eq!(empty.max_von_mises_pa(), 0.0);
    assert_eq!(empty.min_von_mises_pa(), 0.0);
    assert_eq!(empty.max_displacement_m(), 0.0);
    assert!(empty.displacements_m().is_empty());
    let bytes = empty.to_bytes().expect("empty encodes");
    assert_eq!(bytes.len(), 28);
    assert_eq!(WireSurfaceField::from_bytes(&bytes).expect("empty decodes"), empty);
}

#[test]
fn v1_blobs_are_refused_with_a_clear_message() {
    let mut b = golden_bytes();
    put_u32(&mut b, 4, 1);
    let refused = "unsupported surface field version 1 (expected 3, or 2 without frame values)";
    assert_eq!(WireSurfaceField::from_bytes(&b).err().as_deref(), Some(refused));
    // A genuine v1 layout: 28-byte header (nv, nt, min/max vm, max u) + one vertex, no triangles.
    let mut v1 = Vec::new();
    v1.extend_from_slice(b"FXSF");
    for w in [1u32, 1, 0] {
        v1.extend_from_slice(&w.to_le_bytes());
    }
    for f in [0.0f32; 10] {
        v1.extend_from_slice(&f.to_le_bytes());
    }
    assert_eq!(WireSurfaceField::from_bytes(&v1).err().as_deref(), Some(refused));
    // v2 bytes relabelled v3 miss the frame flags: the first frame's displacement byte is not a
    // valid flags byte.
    put_u32(&mut b, 4, 3);
    assert!(WireSurfaceField::from_bytes(&b).is_err());
    put_u32(&mut b, 4, 4);
    assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("version 4"));
    b[0] = b'X';
    assert_eq!(WireSurfaceField::from_bytes(&b).err().as_deref(), Some("invalid surface field magic"));
}

#[test]
fn every_truncation_is_refused() {
    let b = golden_bytes();
    for len in 0..b.len() {
        assert!(WireSurfaceField::from_bytes(&b[..len]).is_err(), "prefix of {len} bytes decoded");
    }
}

#[test]
fn trailing_garbage_is_refused() {
    let mut b = golden_bytes();
    b.push(0);
    let err = WireSurfaceField::from_bytes(&b).expect_err("trailing byte accepted");
    assert!(err.contains("trailing"), "{err}");
}

#[test]
fn out_of_bounds_indices_are_refused() {
    let tris = 28 + 4 * 12;
    let tri_face = tris + 4 * 12;
    let edges = tri_face + 4 * 4;

    let mut b = golden_bytes();
    put_u32(&mut b, tris + 8, 4);
    let err = WireSurfaceField::from_bytes(&b).expect_err("triangle index 4 of 4 vertices accepted");
    assert!(err.contains("triangle index out of bounds"), "{err}");

    let mut b = golden_bytes();
    put_u32(&mut b, tri_face + 4, 2);
    let err = WireSurfaceField::from_bytes(&b).expect_err("face index 2 of 2 names accepted");
    assert!(err.contains("face index out of bounds"), "{err}");

    let mut b = golden_bytes();
    put_u32(&mut b, edges + 4 * 4 + 4, u32::MAX);
    let err = WireSurfaceField::from_bytes(&b).expect_err("edge index u32::MAX accepted");
    assert!(err.contains("edge index out of bounds"), "{err}");

    // The encoder refuses the same mistakes instead of writing a blob the reader would reject.
    let mut f = golden_field();
    f.element_edges.push([0, 4]);
    assert!(f.to_bytes().is_err());
    let mut f = golden_field();
    f.tri_face[0] = 9;
    assert!(f.to_bytes().is_err());
    let mut f = golden_field();
    f.tri_indices[0][0] = 4;
    assert!(f.to_bytes().is_err());
}

#[test]
fn invalid_field_location_and_value_counts_are_refused() {
    let base = golden_bytes();
    let loc = find(&base, b"von_mises_avg") + "von_mises_avg".len() + 4 + 2;
    assert_eq!(base[loc], 0);
    for byte in [2u8, 7, 255] {
        let mut b = base.clone();
        b[loc] = byte;
        let err = WireSurfaceField::from_bytes(&b).expect_err("bad location byte accepted");
        assert!(err.contains(&format!("invalid location byte {byte}")), "{err}");
    }
    // A node field declaring the triangle-corner count (and vice versa) is refused.
    let mut b = base.clone();
    b[loc] = 1;
    let err = WireSurfaceField::from_bytes(&b).expect_err("node field read as corners");
    assert!(err.contains("expected 12"), "{err}");

    let mut f = golden_field();
    f.frames[0].fields[1].values.pop();
    assert!(f.to_bytes().is_err());
    let mut f = golden_field();
    f.frames[1].displacements_m.pop();
    assert!(f.to_bytes().is_err());
}

#[test]
fn hostile_headers_never_panic_or_over_allocate() {
    let mut b = golden_bytes();
    put_u32(&mut b, 8, MAX_SURFACE_VERTICES as u32);
    assert!(WireSurfaceField::from_bytes(&b).is_err());
    let mut b = golden_bytes();
    put_u32(&mut b, 8, MAX_SURFACE_VERTICES as u32 + 1);
    assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("exceeds limit"));
    for (off, max) in [(12, MAX_SURFACE_TRIANGLES), (16, MAX_SURFACE_EDGES), (20, MAX_SURFACE_FACES), (24, MAX_SURFACE_FRAMES)] {
        let mut b = golden_bytes();
        put_u32(&mut b, off, max as u32 + 1);
        assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("exceeds limit"));
        put_u32(&mut b, off, max as u32);
        assert!(WireSurfaceField::from_bytes(&b).is_err());
    }
    // An over-long or non-UTF-8 face name.
    let names = 28 + 4 * 12 + 4 * 12 + 4 * 4 + 6 * 8;
    let mut b = golden_bytes();
    put_u32(&mut b, names, MAX_SURFACE_STRING_BYTES as u32 + 1);
    assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("exceeds limit"));
    let mut b = golden_bytes();
    b[names + 4] = 0xFF;
    assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("UTF-8"));
}

#[test]
fn golden_v3_binary_round_trips_byte_for_byte() {
    let expected = golden_v3_bytes();
    if std::env::var_os("FX_UPDATE_GOLDEN").is_some() {
        std::fs::write(GOLDEN_V3_PATH, &expected).expect("write golden v3");
    }
    let on_disk = std::fs::read(GOLDEN_V3_PATH).expect("golden v3 fixture exists");
    assert_eq!(on_disk, expected, "encoder output drifted from the frozen FXSF v3 golden");
    let decoded = WireSurfaceField::from_bytes(&on_disk).expect("golden v3 decodes");
    assert_eq!(decoded, golden_field_v3());
    assert_eq!(decoded.to_bytes().expect("re-encode"), on_disk);
    // v3 adds exactly 13 bytes per frame (flags, f64 value, u32 sample index); nothing else
    // grows but frame 1's label ("Mode 1" became "100.04 Hz", 3 bytes longer).
    assert_eq!(on_disk.len(), golden_bytes().len() + 2 * 13 + 3);
}

#[test]
fn only_frame_values_switch_the_encoder_to_v3() {
    let version = |b: &[u8]| u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    assert!(!golden_field().has_frame_values());
    assert_eq!(version(&golden_bytes()), SURFACE_FIELD_VERSION_V2);
    assert!(golden_field_v3().has_frame_values());
    assert_eq!(version(&golden_v3_bytes()), SURFACE_FIELD_VERSION);
    // A v2 blob decodes with no frame identity.
    let v2 = WireSurfaceField::from_bytes(&golden_bytes()).expect("v2 decodes");
    assert!(v2.frames.iter().all(|f| f.value.is_none() && f.sample_index.is_none()));
    // A sample index alone (or a value alone) is enough, and each round-trips on its own.
    for (value, sample_index) in [(None, Some(0)), (Some(0.0), None), (Some(-1.5e-9), Some(u32::MAX))] {
        let mut f = golden_field();
        f.frames[0].value = value;
        f.frames[0].sample_index = sample_index;
        let bytes = f.to_bytes().expect("encodes");
        assert_eq!(version(&bytes), SURFACE_FIELD_VERSION);
        let back = WireSurfaceField::from_bytes(&bytes).expect("decodes");
        assert_eq!(back, f);
        assert_eq!(back.to_bytes().expect("re-encodes"), bytes);
    }
}

#[test]
fn golden_v3_frame_record_has_the_frozen_layout() {
    let b = std::fs::read(GOLDEN_V3_PATH).expect("golden v3 fixture exists");
    assert_eq!(&b[0..4], b"FXSF");
    assert_eq!(u32::from_le_bytes([b[4], b[5], b[6], b[7]]), 3, "version");
    // Frame 0: no flags, a zero value and a zero index, then its max displacement.
    let at = flags_offset(&b, "Static");
    assert_eq!(b[at], 0);
    assert_eq!(&b[at + 1..at + 13], &[0u8; 12]);
    assert_eq!(f32::from_le_bytes([b[at + 13], b[at + 14], b[at + 15], b[at + 16]]), 5e-6);
    // Frame 1: both flags, the value as an f64 and the index as a u32, little-endian.
    let at = flags_offset(&b, "100.04 Hz");
    assert_eq!(b[at], 0b11);
    let mut value = [0u8; 8];
    value.copy_from_slice(&b[at + 1..at + 9]);
    assert_eq!(f64::from_le_bytes(value), 100.04);
    assert_eq!(u32::from_le_bytes([b[at + 9], b[at + 10], b[at + 11], b[at + 12]]), 3);
}

#[test]
fn bad_v3_frame_records_are_refused() {
    let base = golden_v3_bytes();
    let none = flags_offset(&base, "Static");
    let both = flags_offset(&base, "100.04 Hz");
    // Unknown flag bits.
    for flags in [4u8, 0x80, 0xFF] {
        let mut b = base.clone();
        b[both] = flags;
        assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("unknown flags"), "{flags:#x}");
    }
    // A present value that is not finite.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut b = base.clone();
        b[both + 1..both + 9].copy_from_slice(&bad.to_le_bytes());
        assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("non-finite"), "{bad}");
        let mut f = golden_field_v3();
        f.frames[1].value = Some(bad);
        assert!(f.to_bytes().unwrap_err().contains("non-finite"), "{bad}");
    }
    // An absent value or index stored as anything but zero (even −0.0).
    let mut b = base.clone();
    b[none + 1..none + 9].copy_from_slice(&(-0.0f64).to_le_bytes());
    assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("value its flags mark absent"));
    let mut b = base.clone();
    b[none + 9] = 1;
    assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("sample index its flags mark absent"));
    // Every truncation and a trailing byte.
    for len in 0..base.len() {
        assert!(WireSurfaceField::from_bytes(&base[..len]).is_err(), "prefix of {len} bytes decoded");
    }
    let mut b = base.clone();
    b.push(0);
    assert!(WireSurfaceField::from_bytes(&b).unwrap_err().contains("trailing"));
}
