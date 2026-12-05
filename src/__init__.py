import os
import sys

# gym_hil builds a mujoco Renderer in __init__ even in state mode, so headless linux
# (PACE nodes) needs EGL. must be set before mujoco is imported anywhere.
# macOS: leave unset, mujoco's default works. override by exporting MUJOCO_GL yourself.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
