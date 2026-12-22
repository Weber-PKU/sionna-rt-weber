"""Write the job files and the run queue of a stage-3 batch.

Usage (from the site folder): python -s $RTFLOW/tools/stage3_jobs.py <batch>      (batches: test, B1, ..., B6; S4 for stage 4; EX1 = rt_runs/campus_pku/v04_example;
W5 = EX1 under sionna-rt 2.2.1+weber.1 and 2.2.1; W6 = the third pass on the shelter fixture, rt_runs/campus_pku/v04_shelter;
W7-W9 = regression, convergence and adoption checks of the custom build; S4 runs on PROD, the production settings)
Jobs go to jobs/stage3/<batch>/<name>.json; the queue (one shell command per line, to be run from the site folder on the server, e.g. ~/campus_rt
on a server with CUDA_VISIBLE_DEVICES set by the scheduler) to jobs/stage3/<batch>/queue.txt.
"""
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
PASS1 = dict(max_depth=3, samples_per_src=128_000_000, max_num_paths_per_src=1_000_000, los=True,
             specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=True,
             edge_diffraction=False, diffraction_lit_region=True, seed=7)
BASE = {"scene": {"version": "v04", "detail": "simple", "clutter": True}, "library_version": 1,
        "probes": "channels/campus_pku/probes_v1.json", "pass2": None}
# The production settings of 2026-12-19, kept so that these study batches stay as they were run. New jobs do not use
# them: the current ones are in rtlib/jobspec.py and tools/job.py writes them. At the time: 12-sided trunks (scene export rt_t12) of live wood (library v2)
# under sionna-rt 2.2.1+weber.2; stage3_run refuses a job whose "sionna_rt" differs from the installed version.
PROD = {"scene": {**BASE["scene"], "rt_dir": "rt_t12"}, "library_version": 2, "sionna_rt": "2.2.1+weber.2"}


def job(name, pass1=None, note="", **kw):
    j = {**BASE, "name": name, "note": note, "pass1": {**PASS1, **(pass1 or {})}}
    for k, v in kw.items():
        j[k] = {**j[k], **v} if isinstance(v, dict) and isinstance(j.get(k), dict) else v
    return j


def batch(name):
    if name == "test":
        return [job("test_r016_d3", {"samples_per_src": 16_000_000}, "pipeline test", max_probes_per_bs=4,
                    pass2=dict(PASS1, max_depth=2, samples_per_src=1_000_000, max_num_paths_per_src=4_000_000,
                               los=False, diffuse_reflection=True, diffraction=False))]
    if name == "B1":
        J = []
        for r in (32, 64, 128, 256, 512):                                   # ray ladder, depth 3
            J.append(job(f"r{r:03d}_d3", {"samples_per_src": r * 1_000_000}, "ray ladder, depth 3"))
        for d in (2, 4, 5):                                                  # depth ladder at 1.28e8
            J.append(job(f"r128_d{d}", {"max_depth": d}, "depth ladder at 1.28e8 rays"))
        J.append(job("r512_d4", {"samples_per_src": 512_000_000, "max_depth": 4}, "reference candidate"))
        J.append(job("r128_d3_nodiff", {"diffraction": False}, "mechanism: no diffraction"))
        J.append(job("r128_d3_nolit", {"diffraction_lit_region": False}, "mechanism: diffraction in the lit region off"))
        J.append(job("r128_d3_dp05", None, "diffraction sampling probability 0.5 (Sionna default 0.2)",
                     diffraction_sampling_probability=0.5))
        J.append(job("r128_d3_seed2", {"seed": 2}, "seed variability"))
        J.append(job("r128_d3_full", None, "mesh: v04 full", scene={"detail": "full"}))
        J.append(job("r512_d3_full", {"samples_per_src": 512_000_000}, "mesh: v04 full at 5.12e8", scene={"detail": "full"}))
        return J
    if name == "B2":                                                         # depth 4-7 under one code version
        J = []
        for d in (4, 5, 6, 7):
            J.append(job(f"r256_d{d}", {"samples_per_src": 256_000_000, "max_depth": d},
                         "depth ladder at 2.56e8" + (" (reference)" if d == 7 else "")))
        for d in (5, 6, 7):
            J.append(job(f"r128_d{d}", {"max_depth": d}, "depth ladder at 1.28e8"))
        J.append(job("r512_d5", {"samples_per_src": 512_000_000, "max_depth": 5}, "rays at depth 5"))
        J.append(job("u4x128_d5", {"max_depth": 5, "seeds": [7, 2, 11, 13]}, "union of 4 seeds x 1.28e8 at depth 5"))
        J.append(job("u4x128_d6", {"max_depth": 6, "seeds": [7, 2, 11, 13]}, "union of 4 seeds x 1.28e8 at depth 6"))
        return J
    if name == "B3":                                                         # diffuse pass on the depth-6 first pass
        import yaml
        lib = yaml.safe_load((CODE / "radio_materials/library_v1.yaml").read_text(encoding="utf-8"))["entries"]
        P1 = {"samples_per_src": 256_000_000, "max_depth": 6}
        P2 = dict(PASS1, max_depth=2, samples_per_src=1_000_000, max_num_paths_per_src=4_000_000, los=False,
                  specular_reflection=True, diffuse_reflection=True, diffraction=False)

        def facades(**sc):                                                   # override the facade entries' scattering
            return {e: {"scattering": {**lib[e]["scattering"], **sc}} for e in ("brick_wall", "concrete_wall")}

        def all_s(v):                                                        # every entry's scattering coefficient
            return {e: {"scattering": {**x["scattering"], "S": v}} for e, x in lib.items()}

        J = [job("p1_s0", P1, "first pass only, all scattering coefficients 0 (no diffuse, unscaled specular)",
                 material_overrides=all_s(0.0)),
             job("p1_lib", P1, "first pass only, library S (specular scaled by sqrt(1 - S^2), no diffuse)")]
        for sv in (0.2, 0.3, 0.4):
            J.append(job(f"d2_fs{int(sv * 10)}", P1, f"diffuse depth 2, 1e6 samples, facade S {sv}, directive alpha_r 4",
                         pass2=P2, material_overrides=facades(S=sv)))
        J.append(job("d2_fs3_lamb", P1, "facade S 0.3 with a Lambertian pattern", pass2=P2,
                     material_overrides=facades(S=0.3, pattern="lambertian")))
        J.append(job("d1_fs3", P1, "diffuse depth 1", pass2=dict(P2, max_depth=1)))
        J.append(job("d3_fs3", P1, "diffuse depth 3", pass2=dict(P2, max_depth=3)))
        J.append(job("d2_fs3_n4", P1, "diffuse 4e6 samples", pass2=dict(P2, samples_per_src=4_000_000,
                                                                         max_num_paths_per_src=8_000_000)))
        J.append(job("d2_fs3_seed2", P1, "diffuse seed 2", pass2=dict(P2, seed=2)))
        J.append(job("d2_fs3_seed11", P1, "diffuse seed 11", pass2=dict(P2, seed=11)))
        J.append(job("d2_fs3_full", P1, "full mesh with the diffuse pass", pass2=P2, scene={"detail": "full"}))
        # d2_fs3_full stops at the guard: one receiver of the full mesh stores 3.3e6 candidates at depth 6, occupancy
        # 0.0033 of the largest table (1e9 slots). For this diagnostic comparison only, accept occupancy up to 0.01
        # (false-duplicate drops up to about 2 % of the candidates, LESSONS 5); production uses the simple mesh.
        J.append(job("d2_fs3_full_occ10", P1, "full mesh with the diffuse pass, guard occupancy limit 0.01 (diagnostic)",
                     pass2=P2, scene={"detail": "full"}, guard={"occupancy_limit": 0.01}))
        return J
    if name == "B4":                                                         # material sensitivities (stage 1, provisional)
        from rtlib.materials import vegetation_permittivity
        P1 = {"samples_per_src": 256_000_000, "max_depth": 6}
        P2 = B4_PASS2
        eps_w, sig_w = vegetation_permittivity(3.5, 0.5)
        J = [job("base", P1, "chosen configuration, library v1 (same seeds as every B4 job)", pass2=P2),
             job("base_rerun", P1, "base again: run-to-run noise at the same seeds, the floor for every B4 comparison",
                 pass2=P2),
             job("win_single6", P1, "window_glass = one 6 mm ITU glass pane instead of the 6+12A+6 double-glazing fit",
                 pass2=P2, material_overrides={"window_glass": {"model": {"itu": "glass"}, "thickness_m": 0.006}}),
             job("curtain_clear", P1, "coated_glass = clear double glazing (fit igu_6_12_6) instead of the low-E fit",
                 pass2=P2, material_overrides={"coated_glass": {"model": {"fit": "igu_6_12_6"}}}),
             job("noclutter", P1, "street clutter (bicycles, carts) removed", pass2=P2, scene={"clutter": False}),
             job("trunk_moist", P1, f"tree_wood = live wood, Ulaby-El-Rayes mg 0.5: eps {eps_w:.2f}, sigma {sig_w:.3f} S/m "
                 "(half-space 1 m); also binds wooden planters", pass2=P2,
                 material_overrides={"tree_wood": {"model": {"law": [round(eps_w, 3), 0.0, round(sig_w, 4), 0.0],
                                                             "validity_ghz": [3.4, 3.6]}}}),
             job("lawn_vdry", P1, "lawn_ground = ITU very dry ground (half-space 10 m: its loss is 3.3 dB/m)", pass2=P2,
                 material_overrides={"lawn_ground": {"model": {"itu": "very_dry_ground"}, "rt_thickness_m": 10.0}})]
        return J
    if name == "B5":                                                         # trunk shape: 24-sided against 6-sided prisms
        from rtlib.materials import vegetation_permittivity
        P1 = {"samples_per_src": 256_000_000, "max_depth": 6}
        eps_w, sig_w = vegetation_permittivity(3.5, 0.5)
        moist = {"tree_wood": {"model": {"law": [round(eps_w, 3), 0.0, round(sig_w, 4), 0.0], "validity_ghz": [3.4, 3.6]}}}
        t24 = {"rt_dir": "rt_t24"}
        return [job("t24_dry", P1, "24-sided trunks (rt_t24), ITU dry wood: compare with B4 base", pass2=B4_PASS2, scene=t24),
                job("t24_moist", P1, "24-sided trunks (rt_t24), live wood as B4 trunk_moist: compare with t24_dry and trunk_moist",
                    pass2=B4_PASS2, scene=t24, material_overrides=moist)]
    if name == "B6":                                                         # 12-sided trunks (best match in tools/check_cylinder.py)
        from rtlib.materials import vegetation_permittivity
        P1 = {"samples_per_src": 256_000_000, "max_depth": 6}
        eps_w, sig_w = vegetation_permittivity(3.5, 0.5)
        moist = {"tree_wood": {"model": {"law": [round(eps_w, 3), 0.0, round(sig_w, 4), 0.0], "validity_ghz": [3.4, 3.6]}}}
        t12 = {"rt_dir": "rt_t12"}
        return [job("t12_dry", P1, "12-sided trunks (rt_t12), ITU dry wood", pass2=B4_PASS2, scene=t12),
                job("t12_moist", P1, "12-sided trunks (rt_t12), live wood as B4 trunk_moist", pass2=B4_PASS2, scene=t12,
                    material_overrides=moist)]
    if name == "V1":                                                         # Sionna 2.0.1 against 2.2.0 on the same jobs
        P1 = {"samples_per_src": 128_000_000, "max_depth": 4}
        P2 = dict(PASS1, max_depth=2, samples_per_src=1_000_000, max_num_paths_per_src=2_000_000, los=False,
                  specular_reflection=True, diffuse_reflection=True, diffraction=False)
        return [job("seed7", P1, "depth 4, 1.28e8 rays, diffuse depth 2 at 1e6; run under 2.0.1 and under 2.2.0", pass2=P2),
                job("seed2", P1, "the same with seed 2 for both passes: the sampling floor", pass2=dict(P2, seed=2),
                    ) | {"pass1": {**PASS1, **P1, "seed": 2}}]
    if name == "EX1":                                                        # RT runs for the viewer (rt_runs/campus_pku/v04_example)
        from rtlib.materials import vegetation_permittivity
        P1 = {"samples_per_src": 256_000_000, "max_depth": 6}
        eps_w, sig_w = vegetation_permittivity(3.5, 0.5)
        live = {"tree_wood": {"model": {"law": [round(eps_w, 3), 0.0, round(sig_w, 4), 0.0], "validity_ghz": [3.4, 3.6]}}}
        common = dict(pass2=CHOSEN_PASS2, run_format=1, vertex_top={"pass1": None, "pass2": 2000}, site="campus_pku")
        return [job("t6_dry", P1, "v04 as built: six-sided trunks, ITU dry wood; stage-3 probes", **common),
                job("t12_dry", P1, "12-sided trunks (rt_t12), ITU dry wood; stage-3 probes", scene={"rt_dir": "rt_t12"}, **common),
                job("t12_live", P1, "12-sided trunks (rt_t12), live wood (Ulaby-El-Rayes mg 0.5); stage-3 probes",
                    scene={"rt_dir": "rt_t12"}, material_overrides=live, **common)]
    if name in ("W5", "W6"):
        # sionna-rt 2.2.1+weber.1 (item 65). W5: the EX1 runs again under the custom build (env sionna_weber, suffix
        # _w1) and under upstream 2.2.1 (env sionna_221, suffix _v221); EX1 itself is the 2.0.1 reference.
        # W6: the third (transmission) pass on the shelter fixture (tools/make_fixture_shelter.py).
        ex = {j["name"]: j for j in batch("EX1")}
        P3 = dict(PASS1, max_depth=5, samples_per_src=256_000_000, refraction=True, transmit_entries=["glass_shelter"])
        if name == "W5":
            t6 = ex["t6_dry"]
            return [{**j, "name": f"{n}_{sfx}", "note": j["note"] + f"; sionna-rt {ver}"}
                    for sfx, ver in (("w1", "2.2.1+weber.1 (env sionna_weber)"), ("v221", "2.2.1 (env sionna_221)"))
                    for n, j in ex.items()] + [
                {**t6, "name": "t6_dry_shelter_p123_w1", "scene": {**t6["scene"], "rt_dir": "rt_shelter"}, "pass3": P3,
                 "vertex_top": {**t6["vertex_top"], "pass3": None},
                 "note": "v04 with the glass-shelter fixture, passes 1-3, sionna-rt 2.2.1+weber.1 (env sionna_weber): "
                         "cost of the third pass on the 240 stage-3 probes; away from the shelter it must equal t6_dry_w1"}] + [
                {**ex[f"t12_{w}"], "name": f"t16_{w}_w1", "scene": {**ex[f"t12_{w}"]["scene"], "rt_dir": "rt_t16"},
                 "note": ex[f"t12_{w}"]["note"].replace("12-sided trunks (rt_t12)", "16-sided trunks (rt_t16)")
                 + "; sionna-rt 2.2.1+weber.1 (env sionna_weber)"} for w in ("dry", "live")]
        fx = dict(probes="channels/campus_pku/probes_shelter_v1.json")
        base = ex["t6_dry"]
        return [{**base, **fx, "name": "plain", "note": "v04 without the shelter; fixture probes"},
                {**base, **fx, "name": "shelter_p12", "scene": {**base["scene"], "rt_dir": "rt_shelter"},
                 "note": "v04 with the glass shelter, passes 1-2 only (the shelter blocks)"},
                {**base, **fx, "name": "shelter_p123", "scene": {**base["scene"], "rt_dir": "rt_shelter"}, "pass3": P3,
                 "vertex_top": {**base["vertex_top"], "pass3": None},
                 "note": "v04 with the glass shelter, passes 1-3 (transmission through glass_shelter)"}]
    if name == "W8":
        # convergence re-check under sionna-rt 2.2.1+weber.1 (item 65): the stage-3 first pass (depth 6, 2.56e8 rays,
        # seed 7, as in EX1) against depth 7 on the same rays, half the rays, and other rays (seed 2); first pass only
        P = {"samples_per_src": 256_000_000, "max_depth": 6}
        base = dict(probes="channels/campus_pku/probes_v1.json", pass2=None)
        return [job("w8_d6_r256", P, "first pass as chosen in stage 3", **base),
                job("w8_d7_r256", {**P, "max_depth": 7}, "depth 7, same rays", **base),
                job("w8_d6_r128", {**P, "samples_per_src": 128_000_000}, "half the rays", **base),
                job("w8_d6_r256_s2", {**P, "seed": 2}, "other rays (seed 2)", **base)]
    if name == "W7":
        # regression and cross-host check (item 65): the first 4 stage-3 probes of every station with the EX1 t12_live
        # settings; run under 2.0.1 with the current code (against v04_example/t12_live) and under the custom build on
        # every host (against each other)
        return [{**batch("EX1")[2], "name": "t12_live_16", "max_probes_per_bs": 4,
                 "note": "EX1 t12_live on the first 4 probes of each station (regression and cross-host check)"}]
    if name == "S4":                                                         # stage 4: every station to every user point
        P1 = {"samples_per_src": 256_000_000, "max_depth": 6}
        return [job(f"{b}_{k}", P1, f"stage 4: station {b} to every 4th user point from the {k}th (links_v1)",
                    pass2=CHOSEN_PASS2, probes="channels/campus_pku/links_v1.json", bs=[b], part=[k, 4], **PROD)
                for b in ("N", "J", "S", "E") for k in range(4)]
    if name == "W9":
        # adoption check of the production settings (item 65): W7's 16 links with PROD (library v2 instead of the
        # live-wood override) under 2.2.1+weber.2 (adds PR #103); compare with W7 under weber.1 on the same host
        return [job("prod_16", {"samples_per_src": 256_000_000, "max_depth": 6},
                    "production settings (PROD) on W7's 16 links, sionna-rt 2.2.1+weber.2", pass2=CHOSEN_PASS2,
                    run_format=1, vertex_top={"pass1": None, "pass2": 2000}, site="campus_pku", max_probes_per_bs=4,
                    **PROD)]
    raise ValueError(name)


# Diffuse pass chosen in batch B3 (results/campus_pku/v04/sim_check/stage3/README.md): depth 3 (+1.1 dB of shadowed
# diffuse power over depth 2 for +30 % of a cheap pass), 4e6 samples (3-4x more effective scatterers than 1e6, no
# single dominant hit), the buffer of d2_fs3_n4. B4's base job is its first run at depth 3.
B4_PASS2 = dict(PASS1, max_depth=3, samples_per_src=4_000_000, max_num_paths_per_src=8_000_000, los=False,
                specular_reflection=True, diffuse_reflection=True, diffraction=False)
# The same pass with a smaller candidate buffer for production: B3's 4e6-sample pass stored at most 4e5 candidates
# (fill 5 % of 8e6), and the buffer costs about 1.1 kB per candidate of GPU memory. Paths are identical while the
# guard keeps the fill below one half (it enlarges the buffer of a single receiver when needed).
CHOSEN_PASS2 = dict(B4_PASS2, max_num_paths_per_src=2_000_000)


if __name__ == "__main__":
    b = sys.argv[1]
    stage = "stage4" if b.startswith("S4") else "stage3"
    d = ROOT / "jobs" / stage / b
    outdir = f"~/campus_rt_runs/{stage}/{b}"
    if b == "EX1":                                                       # RT runs go to rt_runs/<site>/<group>/<run>
        d, outdir = ROOT / "jobs/rt_runs/v04_example", "~/campus_rt_runs/rt_runs/campus_pku/v04_example"
    if b == "W5":
        d, outdir = ROOT / "jobs/rt_runs/v04_example_w5", "~/campus_rt_runs/rt_runs/campus_pku/v04_example"
    if b == "W6":
        d, outdir = ROOT / "jobs/rt_runs/v04_shelter", "~/campus_rt_runs/rt_runs/campus_pku/v04_shelter"
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    for j in batch(b):
        (d / f"{j['name']}.json").write_text(json.dumps(j, indent=1))
        lines.append(f"python -s $RTFLOW/tools/stage3_run.py {d.relative_to(ROOT).as_posix()}/{j['name']}.json {outdir}/{j['name']}")
    (d / "queue.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} jobs in {d}")
