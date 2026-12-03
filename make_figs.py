"""make_figs.py - gambar laporan Tugas Analisis (memakai API modul + lab_extra). Butuh numpy, matplotlib."""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from fk import Bone, forward_kinematics, running_example
from ik import solve_two_bone_ik
from spline import sample_path, load_camera_path
import lab_extra as ex

os.makedirs("figs", exist_ok=True)
BIRU, MERAH, HIJAU, ABU = "#1f5fa8", "#c0392b", "#2e7d32", "#777777"
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3})


def rantai(ax, bones, warna, label):
    pos, _ = forward_kinematics(bones)
    xs, ys = zip(*pos)
    ax.plot(xs, ys, "-o", color=warna, lw=3, ms=7, label=label)


# fig1: FK (E1) + dua solusi IK (E2)
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
pos, _ = running_example()
rantai(ax[0], [Bone(3, 30), Bone(2, 60)], BIRU, "30°, 60°")
ax[0].annotate("siku (2.598, 1.500)", pos[1], (0.2, 2.6), arrowprops=dict(arrowstyle="->"))
ax[0].annotate("tangan (2.598, 3.500)", pos[2], (0.2, 3.7), arrowprops=dict(arrowstyle="->"))
ax[0].set_title("Forward kinematics (E1)"); ax[0].set_xlim(-.5, 5.5); ax[0].set_ylim(-.5, 4.5)
t1, t2 = solve_two_bone_ik(3, 2, (4, 1)); b1, b2 = ex.ik_siku_bawah(3, 2, (4, 1))
rantai(ax[1], [Bone(3, t1), Bone(2, t2)], BIRU, f"+θ2, solusi modul ({t1:.1f}°, {t2:.1f}°)")
rantai(ax[1], [Bone(3, b1), Bone(2, b2)], MERAH, f"−θ2, solusi cermin ({b1:.1f}°, {b2:.1f}°)")
ax[1].plot([4], [1], "k*", ms=14, label="target (4, 1)")
th = np.linspace(0, 2 * np.pi, 200)
for r in (1, 5):
    ax[1].plot(r * np.cos(th), r * np.sin(th), "--", color=ABU, lw=.8)
ax[1].set_title("IK 2-bone: dua solusi (cermin), satu target"); ax[1].legend(fontsize=8, loc="lower left")
ax[1].set_xlim(-1, 6); ax[1].set_ylim(-3.5, 5.5)
for a in ax:
    a.set_aspect("equal"); a.set_xlabel("x"); a.set_ylabel("y")
fig.tight_layout(); fig.savefig("figs/fig1_fk_ik.png", dpi=170); plt.close(fig)

# fig1b: rantai sendiri
fig, a = plt.subplots(figsize=(4.6, 4.2))
rantai(a, ex.LAMPU_MEJA, HIJAU, "lampu meja (65°, −50°, −40°)")
for p in forward_kinematics(ex.LAMPU_MEJA)[0]:
    a.annotate(f"({p[0]:.1f}, {p[1]:.1f})", p, (p[0] + 2, p[1] - 6), fontsize=8)
a.set_aspect("equal"); a.set_title("Rantai 3-bone (cm)"); a.legend(fontsize=8, loc="upper left")
a.set_xlim(-10, 90); a.set_ylim(-10, 60)
fig.tight_layout(); fig.savefig("figs/fig1b_lampu.png", dpi=170); plt.close(fig)


# fig2: kamera spline + proyeksi M.V.P (kaitan Modul 3)
def persp(fov=55, asp=1.5, n=0.1, f=100.0):
    t = 1 / math.tan(math.radians(fov) / 2)
    return np.array([[t / asp, 0, 0, 0], [0, t, 0, 0], [0, 0, (f + n) / (n - f), 2 * f * n / (n - f)], [0, 0, -1, 0]])


def lookat(eye, tgt, up=(0, 1, 0)):
    eye, tgt, up = map(np.array, (eye, tgt, up))
    f = tgt - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    V = np.eye(4); V[0, :3], V[1, :3], V[2, :3] = r, u, -f
    V[:3, 3] = -V[:3, :3] @ eye
    return V


def candi():
    segs = []
    for w, h0, h1 in [(3.0, 0.0, 1.0), (2.25, 1.0, 2.0), (1.5, 2.0, 3.2), (0.8, 3.2, 4.6)]:   # = tier temple_blockout.gd
        for y in (h0, h1):
            c = [(-w, y, -w), (w, y, -w), (w, y, w), (-w, y, w)]
            segs += [(c[i], c[(i + 1) % 4]) for i in range(4)]
        for sx in (-w, w):
            for sz in (-w, w):
                segs.append(((sx, h0, sz), (sx, h1, sz)))
    return segs


kp = load_camera_path()
s = np.array(sample_path(kp, 10))
fig = plt.figure(figsize=(10, 6.2)); gs = fig.add_gridspec(2, 4)
a0 = fig.add_subplot(gs[0, :2])
a0.plot(s[:, 0], s[:, 2], "-", color=BIRU, label="Catmull–Rom (41 sampel)")
a0.plot([p[0] for p in kp], [p[2] for p in kp], "o", color=MERAH, label="5 titik kontrol")
a0.plot([0], [0], "s", color="k", ms=10, label="candi")
a0.set_aspect("equal"); a0.set_title("Jalur kamera, tampak atas (x–z)"); a0.legend(fontsize=8, loc="center")
a1 = fig.add_subplot(gs[0, 2:])
jarak = np.hypot(*np.diff(s[:, [0, 2]], axis=0).T)
a1.plot(np.linspace(0, 1, len(jarak)), jarak, color=HIJAU)
a1.set_title("Jarak antar sampel (kecepatan kamera)"); a1.set_xlabel("progres jalur"); a1.set_ylabel("m/sampel"); a1.set_ylim(0, jarak.max() * 1.3)
P = persp()
for k, idx in enumerate([0, 13, 27, 40]):
    a = fig.add_subplot(gs[1, k]); V = lookat(s[idx], (0, 2, 0))
    for p, q in candi():
        pa = P @ V @ np.array([*p, 1]); qa = P @ V @ np.array([*q, 1])
        if pa[3] > 0 and qa[3] > 0:
            a.plot([pa[0] / pa[3], qa[0] / qa[3]], [pa[1] / pa[3], qa[1] / qa[3]], color="k", lw=.9)
    a.set_xlim(-1, 1); a.set_ylim(-1.6, 1); a.set_aspect("equal"); a.set_title(f"sampel {idx}: M·V·P", fontsize=9); a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig("figs/fig2_kamera_spline.png", dpi=150); plt.close(fig)

# fig3: gimbal urutan alternatif RxRzRy (A2 butir 3) + slerp
yaws = np.arange(0, 181)
d_roll = [ex.selisih(ex.M_alt(20, 10, r), ex.M_alt(25, 15, r)) for r in yaws]
d_yaw = [ex.selisih(ex.M_alt(20, y, 10), ex.M_alt(15, y, 5)) for y in yaws]
vs, ve = ex.blend()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].semilogy(yaws, np.maximum(d_roll, 1e-17), color=HIJAU, label="roll digeser (uji sumbu roll)")
ax[0].semilogy(yaws, np.maximum(d_yaw, 1e-17), color=MERAH, label="yaw digeser (uji sumbu yaw)")
ax[0].axvline(90, color=ABU, ls="--")
ax[0].annotate("roll=90: 2.78e-17", (90, 2.78e-17), (10, 1e-13), fontsize=8,
               arrowprops=dict(arrowstyle="->"))
ax[0].annotate("yaw=90: 0.086", (90, 0.086), (105, 5e-4), fontsize=8,
               arrowprops=dict(arrowstyle="->"))
ax[0].set_xlabel("sudut uji (derajat)"); ax[0].set_ylabel("maks|ΔM|")
ax[0].set_title("Urutan alternatif: terkunci di roll, bukan yaw"); ax[0].legend(fontsize=8, loc="lower left")
ax[1].plot(range(1, 21), vs, "-o", ms=4, color=BIRU, label="slerp")
ax[1].plot(range(1, 21), ve, "-s", ms=4, color=MERAH, label="blend Euler")
ax[1].set_xlabel("langkah"); ax[1].set_ylabel("sudut per langkah (derajat)"); ax[1].set_ylim(0, 10.5); ax[1].legend()
ax[1].set_title("Kecepatan sudut: slerp konstan, Euler tidak")
fig.tight_layout(); fig.savefig("figs/fig3_gimbal_slerp.png", dpi=170); plt.close(fig)

# fig4: foot-slide
t = np.linspace(0, 5, 51)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(t, 1.0 * t, color=HIJAU, lw=2, label="animasi (1.0 m/s)"); ax[0].plot(t, 1.5 * t, color=MERAH, lw=2, label="root buggy (1.5 m/s)")
ax[0].fill_between(t, t, 1.5 * t, color=MERAH, alpha=.15)
ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("jarak (m)"); ax[0].legend(); ax[0].set_title("Celah tumbuh linear (2.5 m pada 5 s)")
ax[1].plot(t, 0.5 * t, color=MERAH, lw=2, label="buggy: 0.5·t"); ax[1].plot(t, 0 * t, color=HIJAU, lw=2, label="setelah perbaikan: 0")
ax[1].axhline(0.05, color=ABU, ls="--", label="ambang penanda 5 cm"); ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("foot-slide (m)"); ax[1].legend(); ax[1].set_title("Celah sebelum vs sesudah")
fig.tight_layout(); fig.savefig("figs/fig4_footslide.png", dpi=170); plt.close(fig)

# fig5: apakah kubus Euler Godot terkunci? (urutan Python vs YXZ Godot)
ts = np.linspace(0, 2 * np.pi, 200)
pose = lambda x: (20 * math.sin(x), 90.0, 20 * math.sin(x) - 10)
fig, a = plt.subplots(figsize=(6, 3.6))
for nama, M, w in [("RzRyRx (urutan Python modul)", ex.M_modul, BIRU), ("RyRxRz (YXZ, bawaan rotation Godot)", ex.M_godot, MERAH)]:
    ref = M(*pose(0.0)); a.plot(ts, [ex.selisih(ref, M(*pose(x))) for x in ts], color=w, lw=2, label=nama)
a.set_xlabel("t (s)"); a.set_ylabel("selisih matriks vs t = 0"); a.legend(fontsize=8); a.set_title("Sudut gimbal_lock_demo.gd: terkunci atau tidak?")
fig.tight_layout(); fig.savefig("figs/fig5_godot_urutan.png", dpi=170); plt.close(fig)
print(sorted(os.listdir("figs")))
