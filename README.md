# fea-worker

An out-of-process, pure-Rust simulation solver. A CAD app writes a job folder, starts
`fea-worker run <job_dir>`, and reads back the results. The worker never links the CAD app or
its geometry kernel. Everything in it goes through a small, versioned wire protocol.

It's the solver behind the FEA workspace in the
[`main` branch of this SolidCraft fork](https://github.com/jtn0123/solidcraft). The
numerics come from [FieldCraft](https://github.com/tangency-labs/fieldcraft), pinned to an exact
commit.

## What it solves

| Area | Analyses |
|---|---|
| Structural | Linear static, modal, linear buckling, nonlinear static (large displacement, plasticity, contact, bolt preload, Riks arc-length), fatigue, shells, multi-body ties |
| Dynamics | Harmonic response, random vibration (PSD), explicit drop test |
| Thermal | Steady and transient conduction, thermal stress |
| Fluids | Lattice-Boltzmann airflow (external and internal), conjugate heat transfer |
| Optimisation | SIMP topology optimisation with Heaviside projection, symmetry and preserved regions |

Meshes are curved Tet10 (or Tet4) built from exact analytic surfaces. CFD runs on a Cartesian grid
and stops once the flow settles; a run that hits its step limit first is flagged as not converged.
Conjugate heat transfer (`thermal_coupling`) solves the solid and the fluid together in one coupled
finite-volume energy equation on the real fluid conductivity (no artificial raise), with a bounded
upwind-weighted scheme that cannot overshoot; a grid coarser than the thermal boundary layer only
draws a warning. `fluid_conductivity_factor` is always absent from new results and stays in the
protocol only for results cached by older workers.

See [docs/fx-fea-guide.md](https://github.com/jtn0123/solidcraft/blob/main/docs/fx-fea-guide.md) in
the SolidCraft fork for guidance on interpreting results, estimates vs. validated outputs,
convergence checks, material completeness and a worked example.

## Layout

- `crates/fx-sim-wire`: the wire protocol (serde types, `PROTOCOL_VERSION`). Canonical SI units
  (metres, Pa, N, kg/m³). It has no kernel dependencies and builds for `wasm32-unknown-unknown`.
- `crates/worker`: the `fea-worker` binary.

## Build and run

The toolchain is pinned in `rust-toolchain.toml`; rustup picks it up automatically.

```bash
cargo build --release
./target/release/fea-worker self-test      # textbook oracle gates, about 2 minutes in release
./target/release/fea-worker version --json
./target/release/fea-worker run <job_dir> [--max-threads N] [--watch-stdin]
```

`--watch-stdin` makes the worker exit when its parent closes stdin, so a crashed or closed app
never leaves a solver running.

## Tests

```bash
cargo test --release                    # the debug suite works too but takes ~20 minutes
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

The self-test gates compare results with closed-form answers: axial bar, Lamé cylinder, Euler
buckling, cantilever modes, Miles' equation, energy balance in drop tests, duct pressure drop and
more. Every gate must pass in CI.

### Bonded interface checks

**Nested Tet10 meshes.** In a linear static study, the worker can use the coarser
face as main and the finer face as secondary. Each fine triangle must lie within
one coarse triangle and the subdivisions must cover the same flat patch. The
quadratic displacement on each straight-sided coarse triangle is then also
quadratic on every subdivision. The worker reports a role reversal in the solve
warnings and keeps the selected faces.

This rule requires one face per side on distinct bodies, opposite normals and
full coverage in both directions. Neither side may share nodes with a support
or another tie. Contact or a remote load anywhere in the job disables the rule.
The existing overhang and thermal checks apply separately.

**Nonnested Tet10 meshes.** FieldCraft's dual mortar tie carries uniform tractions
exactly but not linear ones, so bending leaves a stress error at such a joint that
depends on the tie direction. Under the same conditions as the nested rule, on flat,
straight-sided, fully overlapping faces with no gap, the worker replaces it with
standard mortar weights D⁻¹M (`consistent.rs`). Tension and pure bending then cross
the joint exactly in either direction. The weights couple all nodes of the joint, so
the rule stops at 1200 nodes on the larger side, for all such joints of a study
together, and at the job's factorization limit for the coupling's own memory. Above that, or if this solve fails, the worker warns and uses the dual tie.

Every other tie stays dual, and so does every tie in any study but a linear static one
(modal, harmonic, buckling, thermal, thermal stress, nonlinear, drop test, topology). There, check local stress under refinement and, for fully overlapping
faces, compare both tie directions. A stable tip displacement alone cannot verify
joint stress. Bodies that differ in stiffness and lateral contraction also have real
stress peaks along the joint's edges, which no tie formulation removes.

Run these tests from the worker root and inspect the diagnostics even when they pass.

```bash
cargo test --release --locked --bin fea-worker -- \
  mortar_tie_transfers_uniform_and_bending_tractions \
  pure_bending_across_matching_and_nested_tet10_ties \
  consistent:: --nocapture --test-threads=1
```

**Load transfer.** For each tie direction, compare the worker's transposed mortar weights
applied to secondary forces with directly integrated main-face forces on flat Tet10 faces.
Uniform tension gives 1 N. Linear traction gives zero force and a 1.6 N·m bending moment.
Require linear displacement reproduction and force and moment balance within relative
10⁻⁹. The nodal L1 residual relative to the direct force vector must also be below 10⁻⁹ for
uniform traction and for the mirrored matching control. Under bending on nonmatching
meshes, inspect this residual separately. Balanced moments alone cannot verify local loads.

**Pure bending.** The FieldCraft static solve uses a clamped, homogeneous beam with zero
Poisson ratio and exactly integrated end traction −Eκz. The exact displacement is
(−κxz, 0, κx²/2) and the only nonzero stress component is σₓₓ = −Eκz. Test the
worker's choice for both requested directions on the same nested mesh pair.
Both solves and the one-piece, matching and coarse-main controls require relative
errors below 10⁻⁸ in displacement, energy and stress. Scale displacement errors by
tip travel and stress errors at integration points and extrapolated element nodes
by outer-fibre stress.

The direct FieldCraft fine-main control bypasses the worker's choice to expose
the original error. Displacement and energy errors must stay below 1% in this
control. Stress error of 1% or more prints `UNQUALIFIED` even if the test passes.
The worker's surface stress jump measures disagreement between adjacent elements and
cannot establish the error against that field.

The `consistent::` tests repeat this on nonnested meshes and opposite diagonals in both
directions, about both axes, with tension, on a tilted joint and with unequal moduli.
They require errors below 10⁻⁸ in displacement, energy, stress and balance, and print
the dual tie's errors beside them. With the dual weights, the worker's solve must
reproduce FieldCraft's within 10⁻⁹.

## Ground rules

- Clean-room only: no GPL, LGPL or AGPL code, and no output of GPL tools used as test oracles.
- Library code never panics on bad input. Errors are `Result`s with a plain-language hint.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT licence](LICENSE-MIT) at your option. Contributions are accepted under the same terms.

Third-party notices — including the copyright, permission, and adaptation notices for code in
`crates/worker/src/drop_test.rs` and `crates/worker/src/assembly.rs` adapted from
[FieldCraft](https://github.com/tangency-labs/fieldcraft) (`fieldcraft-explicit` and `fieldcraft-solver` at commit
`cd61ee7077ff6554d1c80d130f92c19815473381`, `MIT OR Apache-2.0`) — are recorded in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
