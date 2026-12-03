"""lab_extra.py - tambahan Lab 1-3 untuk Tugas Analisis Modul 4.

HANYA memakai API kode modul (fk, ik, spline, quaternion, foot_slide_bug);
file modul tidak diubah. Jalankan: python lab_extra.py
"""
from __future__ import annotations

import math

from fk import Bone, forward_kinematics
from ik import solve_two_bone_ik, UnreachableTarget
from spline import sample_path, catmull_rom_point
from quaternion import (quat_from_axis_angle, slerp, euler_xyz_to_matrix, quat_to_axis_angle)
import foot_slide_bug as fsb

# ---- rantai rancangan sendiri (Lab 1): lampu meja 3-bone, cm. GANTI dengan ukuran Anda.
LAMPU_MEJA = [Bone(40.0, 65.0), Bone(35.0, -50.0), Bone(15.0, -40.0)]
# ---- titik kontrol sendiri (Lab 2): jalur S di bidang xy
TITIK_SENDIRI = [(0, 0), (2, 3), (5, 3.5), (7, 1), (9, 2)]


# ---------- matriks bantu ----------
def mm(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def Rx(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return [[1, 0, 0], [0, c, -s], [0, s, c]]


def Ry(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return [[c, 0, s], [0, 1, 0], [-s, 0, c]]


def Rz(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def M_modul(p, y, r):            # RzRyRx = euler_xyz_to_matrix milik modul (tengah = yaw)
    return euler_xyz_to_matrix(p, y, r)


def M_alt(p, y, r):              # urutan alternatif RxRzRy (tengah = roll)
    return mm(Rx(p), mm(Rz(r), Ry(y)))


def M_godot(p, y, r):            # Node3D.rotation_order bawaan Godot = YXZ -> Ry Rx Rz (tengah = pitch)
    return mm(Ry(y), mm(Rx(p), Rz(r)))


def selisih(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(3) for j in range(3))


def sudut_antara(a, b):
    at = [[a[j][i] for j in range(3)] for i in range(3)]
    r = mm(at, b)
    return math.degrees(math.acos(max(-1.0, min(1.0, (r[0][0] + r[1][1] + r[2][2] - 1) / 2))))


def q_ke_matriks(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def qmul(a, b):
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def qnorm(q):
    return math.sqrt(sum(c * c for c in q))


# ---------- A1: rantai sendiri ----------
def a1():
    pos, ang = forward_kinematics(LAMPU_MEJA)
    print("== A1: rantai lampu meja 3-bone (fk.py modul) ==")
    for i, (p, a) in enumerate(zip(pos[1:], ang), 1):
        print(f"  joint{i} = ({p[0]:.3f}, {p[1]:.3f})  sudut global = {a:.1f} deg")
    # cross-check terpisah: cos/sin langsung pada sudut global
    g = [65.0, 15.0, -25.0]
    x = y = 0.0
    # bukti A1.3: selisih hitungan tangan (cos/sin penuh) vs fk.py TIAP joint,
    # supaya klaim "cocok tepat 0.0e+00" punya cetakan sendiri per joint.
    for i, (L, a) in enumerate(zip([40, 35, 15], g), 1):
        x += L * math.cos(math.radians(a)); y += L * math.sin(math.radians(a))
        e = math.hypot(x - pos[i][0], y - pos[i][1])
        print(f"  selisih joint{i} (tangan vs fk.py) = {e:.1e}")
        assert e < 1e-9
    err = math.hypot(x - pos[-1][0], y - pos[-1][1])
    print(f"  cross-check cos/sin langsung: ujung = ({x:.3f}, {y:.3f}), selisih = {err:.1e}")
    assert err < 1e-9
    d = math.hypot(*pos[-1])
    print(f"  jarak pangkal-ujung = {d:.3f} cm (jangkauan maks = {sum(b.length for b in LAMPU_MEJA):.0f} cm)")


# ---------- A2 ----------
def ik_siku_bawah(l1, l2, target):
    """cermin dari solusi modul (elbow-up): theta2 -> -theta2, theta1 dihitung ulang."""
    t1, t2 = solve_two_bone_ik(l1, l2, target)
    t2b = -t2
    t1b = math.degrees(math.atan2(target[1], target[0])) - math.degrees(
        math.atan2(l2 * math.sin(math.radians(t2b)), l1 + l2 * math.cos(math.radians(t2b))))
    return t1b, t2b


def a2():
    print("== A2: IK dua solusi, reachability ==")
    t1, t2 = solve_two_bone_ik(3.0, 2.0, (4.0, 1.0))
    b1, b2 = ik_siku_bawah(3.0, 2.0, (4.0, 1.0))
    pos, _ = forward_kinematics([Bone(3, b1), Bone(2, b2)])
    e = math.hypot(pos[-1][0] - 4, pos[-1][1] - 1)
    print(f"  siku-atas  (modul): theta1={t1:.2f}, theta2={t2:.2f}")
    print(f"  siku-bawah (cermin): theta1={b1:.2f}, theta2={b2:.2f}, galat FK={e:.1e}")
    for nama, tgt in [("jauh (6,0)", (6.0, 0.0)), ("dekat (0.5,0)", (0.5, 0.0)), ("batas (5,0)", (5.0, 0.0))]:
        try:
            r = solve_two_bone_ik(3.0, 2.0, tgt)
            print(f"  target {nama}: dapat theta=({r[0]:.2f}, {r[1]:.2f})")
        except UnreachableTarget as ex:
            print(f"  target {nama}: UnreachableTarget -> {ex}")
    print("== A2: spline pada 5 titik kontrol sendiri, 4 sampel/segmen ==")
    s = sample_path(TITIK_SENDIRI, samples_per_segment=4)
    print(f"  {len(TITIK_SENDIRI)} titik kontrol -> {len(s)} sampel")
    print("  sampel: " + " ".join(f"({a:.2f},{b:.2f})" for a, b in s))
    lewat = all(any(math.dist(p, c) < 1e-9 for p in s) for c in TITIK_SENDIRI)
    print(f"  melewati semua titik kontrol: {lewat}")
    assert lewat and len(s) == 17


def kunci(M):
    """sumbu mana (pitch/yaw/roll = 90 deg) yang membuat dua sudut lain bisa digeser (+d,+/-d)
    tanpa mengubah matriks."""
    nama = ["pitch", "yaw", "roll"]; out = {}
    for idx in range(3):
        a, b = [i for i in range(3) if i != idx]
        base = [20.0] * 3; base[idx] = 90.0
        ref = M(*base)
        for tanda in (1, -1):
            g = list(base); g[a] += 15; g[b] += 15 * tanda
            if selisih(ref, M(*g)) < 1e-9:
                out[nama[idx]] = (nama[a], nama[b], "+" if tanda > 0 else "-")
    return out


def a2_euler():
    print("== A2: sumbu gimbal-lock per urutan Euler ==")
    for nama, M in [("RzRyRx (modul)", M_modul), ("RxRzRy (alternatif)", M_alt), ("RyRxRz (Godot YXZ)", M_godot)]:
        k = kunci(M)
        print(f"  {nama}: terkunci pada {k}")
    print(f"  modul: max|M(20,90,10)-M(15,90,5)| = {selisih(M_modul(20,90,10), M_modul(15,90,5)):.2e}")
    print(f"  modul: yaw=80 (bukan kunci)        = {selisih(M_modul(20,80,10), M_modul(15,80,5)):.3f}")
    print(f"  alt  : roll=90 (kunci)  M(20,10,90) vs M(25,15,90) = {selisih(M_alt(20,10,90), M_alt(25,15,90)):.2e}")
    print(f"  alt  : yaw=90  (bukan)  M(20,90,10) vs M(15,90,5)  = {selisih(M_alt(20,90,10), M_alt(15,90,5)):.3f}")


# ---------- A2: blend Euler vs slerp, drift norm ----------
def blend():
    print("== A2: blend Euler vs slerp (150 deg mengelilingi (1,1,0), 20 langkah) ==")
    q1 = quat_from_axis_angle((1, 1, 0), 150.0)
    R1 = q_ke_matriks(q1)
    pit = math.degrees(math.atan2(R1[2][1], R1[2][2]))
    yaw = math.degrees(math.asin(max(-1, min(1, -R1[2][0]))))
    rol = math.degrees(math.atan2(R1[1][0], R1[0][0]))
    q0 = (1.0, 0.0, 0.0, 0.0)
    Rs = [q_ke_matriks(slerp(q0, q1, i / 20)) for i in range(21)]
    Re = [M_modul(*(i / 20 * v for v in (pit, yaw, rol))) for i in range(21)]
    vs = [sudut_antara(a, b) for a, b in zip(Rs, Rs[1:])]
    ve = [sudut_antara(a, b) for a, b in zip(Re, Re[1:])]
    print(f"  euler akhir (pitch,yaw,roll) = ({pit:.2f}, {yaw:.2f}, {rol:.2f})")
    print(f"  slerp : per langkah min={min(vs):.3f} maks={max(vs):.3f} rata-rata={sum(vs)/20:.3f} deg")
    print(f"  euler : per langkah min={min(ve):.3f} maks={max(ve):.3f} rata-rata={sum(ve)/20:.3f} deg")
    return vs, ve


def drift(n=1_000_000, renorm=None):
    step = quat_from_axis_angle((1, 2, 3), 0.37); q = (1.0, 0.0, 0.0, 0.0)
    for i in range(1, n + 1):
        q = qmul(q, step)
        if renorm and i % renorm == 0:
            q = tuple(c / qnorm(q) for c in q)
    return abs(qnorm(q) - 1.0)


def a2_drift():
    print("== A2: drift norm quaternion setelah 1.000.000 perkalian ==")
    print(f"  tanpa renormalisasi : |norm-1| = {drift():.3e}")
    print(f"  renorm tiap 1000    : |norm-1| = {drift(renorm=1000):.3e}")


# ---------- A3: foot-slide, dengan marker seperti skrip Godot modul ----------
def a3():
    print("== A3: foot-slide (fungsi modul) ==")
    for v in (1.5, 1.0):
        print(f"  scripted_speed={v}: celah t=1..5 = " + ", ".join(f"{fsb.foot_slide_at(t, v):+.2f}" for t in range(1, 6)) + " m")
    print("  rumus: celah(t) = (scripted_speed - STRIDE_PER_CYCLE*CYCLE_RATE) * t")
    print("== A3: penanda footfall (rumus dari foot_slide_demo.gd, ambang 0.05 m, tiap 0.5 s, loop 8 s) ==")
    for v, nama in ((1.5, "bug"), (1.0, "fixed")):
        merah = 0; total = 0; t = 0.0
        while t <= 8.0 + 1e-9:
            gap = v * t - fsb.STRIDE_PER_CYCLE * fsb.CYCLE_RATE * t
            merah += abs(gap) > 0.05; total += 1; t += 0.5
        print(f"  {nama} (v={v}): {total} penanda, merah={merah}, hijau={total-merah}")
    print(f"  gap pada t=1.25 s (bug) = {fsb.foot_slide_at(1.25, 1.5):.3f} m  (README modul: 0.62 m)")


# ---------- A4: uji paksa + cek urutan Godot ----------
def a4():
    print("== A4: uji paksa Euler (yaw dipatok 90) vs quaternion ==")
    for nama, ax in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1))):
        qt = quat_from_axis_angle(ax, 10.0)
        target = mm(q_ke_matriks(qt), M_modul(0, 90, 0))
        best = min((sudut_antara(M_modul(p, 90.0, r), target), (p, r)) for p in range(-180, 181) for r in range(-180, 181))
        q_pose = quat_from_axis_angle((0, 1, 0), 90.0)
        q_tuju = qmul(qt, q_pose)
        gq = sudut_antara(q_ke_matriks(slerp(q_pose, q_tuju, 1.0)), target)
        print(f"  geser 10 deg di sumbu dunia {nama}: Euler galat min = {best[0]:.2f} deg | quaternion galat = {gq:.1e} deg")
    print("== A4: apakah kubus Euler di gimbal_lock_demo.gd benar-benar terkunci? ==")
    ts = [i * 0.1 for i in range(63)]
    pose = lambda t: (20 * math.sin(t), 90.0, 20 * math.sin(t) - 10)
    for nama, M in (("RzRyRx (urutan Python modul)", M_modul), ("RyRxRz (YXZ, bawaan Node3D.rotation Godot)", M_godot)):
        ref = M(*pose(0.0))
        print(f"  {nama}: selisih matriks maks selama 2*pi detik = {max(selisih(ref, M(*pose(t))) for t in ts):.4f}")


if __name__ == "__main__":
    a1(); a2(); a2_euler(); blend(); a2_drift(); a3(); a4()
