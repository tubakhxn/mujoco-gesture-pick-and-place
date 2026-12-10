#dev/creator-tubakhxn
import sys, subprocess, importlib

def ok(mod):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False

def pip(*pkgs):
    print("  installing:", " ".join(pkgs))
    r = subprocess.call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *pkgs])
    if r != 0:
        print("  pip failed for", pkgs)
        sys.exit(1)

print("Python %d.%d.%d" % sys.version_info[:3])
if sys.version_info < (3, 9) or sys.version_info >= (3, 13):
    print("ERROR: MediaPipe 0.10.21 (hand tracking) needs Python 3.9 - 3.12. Install Python 3.12 from python.org.")
    sys.exit(2)

if ok("mujoco"):
    import mujoco
    print("MuJoCo %s found - keeping it." % mujoco.__version__)
else:
    print("MuJoCo missing")
    pip("mujoco>=3.1")

need_mp = False
if not ok("mediapipe"):
    need_mp = True
else:
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        print("Installed MediaPipe has no mp.solutions.hands -> switching to 0.10.21")
        need_mp = True
if need_mp:
    pip("mediapipe==0.10.21", "numpy>=1.24,<2")
elif not ok("numpy"):
    pip("numpy>=1.24,<2")
if not ok("cv2"):
    pip("opencv-python>=4.8,<4.12")

bad = [m for m in ("numpy", "cv2", "mujoco", "mediapipe") if not ok(m)]
if bad:
    print("Still missing / broken:", bad)
    sys.exit(1)
import mediapipe as mp
if not hasattr(mp, "solutions"):
    print("MediaPipe Hands API unavailable")
    sys.exit(1)
print("All dependencies OK.")
