"""
================================================================================
 Granny RL Agent - Vision-Based Reinforcement Learning Boilerplate
================================================================================

Trains a PPO agent (Stable-Baselines3) to play the first-person horror game
"Granny" purely from screen-captured pixels, using simulated keyboard/mouse
input. No game source/memory access required - this treats the game exactly
like a robot treats the real world: camera in, actions out.

--------------------------------------------------------------------------------
 REQUIREMENTS (save as requirements.txt and `pip install -r requirements.txt`)
--------------------------------------------------------------------------------
    gymnasium
    stable-baselines3[extra]
    torch                  # CUDA build recommended if you have an NVIDIA GPU
    opencv-python
    mss
    dxcam                  # OPTIONAL, Windows only, much faster than mss
    pydirectinput
    pygetwindow             # OPTIONAL, for auto-finding the game window
    numpy

Run on Windows only. Tested conceptually for Python 3.10+.

--------------------------------------------------------------------------------
 HOW TO USE
--------------------------------------------------------------------------------
1. Launch Granny in **windowed** or **borderless windowed** mode (not exclusive
   fullscreen - screen capture APIs generally can't grab exclusive fullscreen).
2. Run `calibrate_capture_region()` at the bottom of this file (uncomment it)
   to find the pixel coordinates of the game window on your monitor.
3. Plug those coordinates into CAPTURE_REGION below.
4. Run this script. You'll have 5 seconds to alt-tab into the game window
   before training starts sending keystrokes.
5. Implement `_detect_game_over()` and `_compute_reward_and_done()` with real
   computer-vision logic once you're ready (see TODOs).
================================================================================
"""

import os
import time
import numpy as np
import cv2

import gymnasium as gym
from gymnasium import spaces

import pydirectinput

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage
from stable_baselines3.common.callbacks import CheckpointCallback

# dxcam is optional and Windows-only. Falls back to mss if unavailable.
try:
    import dxcam
    DXCAM_AVAILABLE = True
except ImportError:
    DXCAM_AVAILABLE = False

import mss


# pydirectinput normally adds a small pause after every call for safety.
# We disable that here for responsiveness; we control timing ourselves.
pydirectinput.PAUSE = 0.0
pydirectinput.FAILSAFE = False  # pydirectinput doesn't support pyautogui-style failsafe corners


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

# Pixel region of the game window on your screen: {"top", "left", "width", "height"}
# Use calibrate_capture_region() below to find these values for your setup.
CAPTURE_REGION = {"top": 40, "left": 0, "width": 1280, "height": 720}

IMG_SIZE = 84            # Observation resized to IMG_SIZE x IMG_SIZE (84 or 112 both fine)
GRAYSCALE = True         # Grayscale reduces input size/compute; set False for RGB
FRAME_DELAY = 0.06       # Seconds to wait after an action before capturing the next frame
MAX_EPISODE_STEPS = 3000 # Truncation safety net (in case game-over detection fails)
CAPTURE_BACKEND = "dxcam" if DXCAM_AVAILABLE else "mss"  # "mss" is safer/simpler, "dxcam" is faster


# ==============================================================================
# 2. SCREEN CAPTURE
# ==============================================================================

class ScreenCapture:
    """
    Grabs a fixed screen region, converts it to grayscale/RGB, and resizes it
    to the target observation size. Supports two backends:
      - "mss":   cross-platform, simple, ~30-60 FPS capable. Good default.
      - "dxcam": Windows-only, uses the Desktop Duplication API via GPU,
                 significantly faster (100+ FPS). Falls back to mss if not
                 installed.
    """

    def __init__(self, region, img_size=84, grayscale=True, backend="mss"):
        self.region = region
        self.img_size = img_size
        self.grayscale = grayscale
        self.backend = backend if (backend != "dxcam" or DXCAM_AVAILABLE) else "mss"

        if self.backend == "dxcam":
            left, top, w, h = region["left"], region["top"], region["width"], region["height"]
            self._dx_region = (left, top, left + w, top + h)  # dxcam wants (left, top, right, bottom)
            self.camera = dxcam.create(output_color="BGR")
            self.camera.start(region=self._dx_region, target_fps=60)
        else:
            # mss.mss() must be created on the same thread that calls grab().
            self.sct = mss.mss()

    def grab(self):
        """Returns a single observation frame as a uint8 numpy array,
        shape (img_size, img_size, 1) if grayscale else (img_size, img_size, 3)."""
        if self.backend == "dxcam":
            frame = self.camera.get_latest_frame()  # BGR np.ndarray, or None if not ready yet
            if frame is None:
                frame = np.zeros((self.region["height"], self.region["width"], 3), dtype=np.uint8)
        else:
            raw = np.array(self.sct.grab(self.region))  # BGRA
            frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

        if self.grayscale:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        frame = cv2.resize(frame, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        if self.grayscale:
            frame = np.expand_dims(frame, axis=-1)  # (H, W) -> (H, W, 1)

        return frame.astype(np.uint8)

    def close(self):
        if self.backend == "dxcam":
            self.camera.stop()


# ==============================================================================
# 3. INPUT CONTROLLER (pydirectinput - works with DirectX-hooked games,
#    unlike plain pyautogui which many 3D games ignore)
# ==============================================================================

class InputController:
    """
    Translates a discrete action id into real keyboard/mouse events.

    Action map:
        0 -> Move forward   (W)
        1 -> Move backward  (S)
        2 -> Strafe left    (A)
        3 -> Strafe right   (D)
        4 -> Turn/look left  (mouse move left)
        5 -> Turn/look right (mouse move right)
        6 -> Interact / grab (E)
    """

    def __init__(self, move_hold_time=0.15, turn_pixels=40):
        self.move_hold_time = move_hold_time  # how long a movement key is held per step
        self.turn_pixels = turn_pixels        # mouse-look sensitivity per turn action
        self._movement_keys = ["w", "a", "s", "d"]

        self.action_map = {
            0: self._move_forward,
            1: self._move_backward,
            2: self._strafe_left,
            3: self._strafe_right,
            4: self._turn_left,
            5: self._turn_right,
            6: self._interact,
        }

    def do(self, action_id: int):
        func = self.action_map.get(int(action_id))
        if func is not None:
            func()

    def _tap_key(self, key):
        pydirectinput.keyDown(key)
        time.sleep(self.move_hold_time)
        pydirectinput.keyUp(key)

    def _move_forward(self):
        self._tap_key("w")

    def _move_backward(self):
        self._tap_key("s")

    def _strafe_left(self):
        self._tap_key("a")

    def _strafe_right(self):
        self._tap_key("d")

    def _turn_left(self):
        pydirectinput.moveRel(-self.turn_pixels, 0)

    def _turn_right(self):
        pydirectinput.moveRel(self.turn_pixels, 0)

    def _interact(self):
        pydirectinput.press("e")

    def release_all(self):
        """Safety net: releases every movement key. Call this on reset/close
        so a crashed episode never leaves a key stuck down."""
        for key in self._movement_keys:
            pydirectinput.keyUp(key)


# ==============================================================================
# 4. CUSTOM GYMNASIUM ENVIRONMENT
# ==============================================================================

class GrannyEnv(gym.Env):
    """
    A Gymnasium environment that treats the Granny game window as a black box:
    observation = screen pixels, action = simulated key/mouse input.
    """

    metadata = {"render_modes": ["human"], "render_fps": 15}

    def __init__(
        self,
        capture_region=CAPTURE_REGION,
        img_size=IMG_SIZE,
        grayscale=GRAYSCALE,
        frame_delay=FRAME_DELAY,
        max_episode_steps=MAX_EPISODE_STEPS,
        capture_backend=CAPTURE_BACKEND,
    ):
        super().__init__()

        channels = 1 if grayscale else 3
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(img_size, img_size, channels), dtype=np.uint8
        )
        self.action_space = spaces.Discrete(7)  # see InputController docstring

        self.capturer = ScreenCapture(capture_region, img_size, grayscale, capture_backend)
        self.controller = InputController()

        self.frame_delay = frame_delay
        self.max_episode_steps = max_episode_steps
        self.current_step = 0

    # -- core Gym API -----------------------------------------------------

    def step(self, action):
        # 1. Execute the chosen action in the game
        self.controller.do(action)

        # 2. Let the game simulate/render the effect of that action
        time.sleep(self.frame_delay)

        # 3. Observe the resulting state
        obs = self.capturer.grab()

        # 4. Reward + termination (PLACEHOLDER - replace with real CV logic)
        reward, terminated = self._compute_reward_and_done(obs)

        self.current_step += 1
        truncated = self.current_step >= self.max_episode_steps

        info = {}
        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Release any keys that might still be held from the previous episode
        self.controller.release_all()
        self.current_step = 0

        # TODO: Trigger an actual in-game restart here, e.g.:
        #   - press a "new game" hotkey you've bound
        #   - wait out a death/respawn animation
        #   - click a "Play Again" button location with pydirectinput.click(x, y)
        # For now we just pause briefly to let the game settle.
        time.sleep(1.0)

        obs = self.capturer.grab()
        info = {}
        return obs, info

    def render(self):
        # Pops up a debug window showing exactly what the agent "sees".
        frame = self.capturer.grab()
        cv2.imshow("GrannyEnv - Agent Observation", frame)
        cv2.waitKey(1)

    def close(self):
        self.controller.release_all()
        self.capturer.close()
        cv2.destroyAllWindows()

    # -- reward / termination placeholders --------------------------------

    def _compute_reward_and_done(self, obs):
        """
        PLACEHOLDER reward shaping. Replace this with real logic once your
        CV pipeline is ready. Ideas for later:
          - +1 per step survived (current behavior)
          - + bonus for visual "progress" (e.g. optical flow / novel frame
            detection to discourage standing still in a corner)
          - - penalty for colliding with a wall (e.g. compare successive
            frames for near-zero visual change while moving forward)
          - large negative reward + terminated=True on jumpscare/game-over
            detection (see _detect_game_over)
        """
        reward = 1.0
        terminated = self._detect_game_over(obs)
        if terminated:
            reward = -10.0  # penalize dying
        return reward, terminated

    def _detect_game_over(self, obs):
        """
        PLACEHOLDER game-over detector - currently always returns False.

        Implementation ideas once you're ready:
          1. Template matching: cv2.matchTemplate() against a saved screenshot
             of Granny's jumpscare / "You got caught" screen.
          2. Color heuristic: Granny's death screen has a distinctive red
             vignette - check if the mean red channel intensity spikes above
             a threshold in the outer frame region.
          3. OCR: run pytesseract on the frame to look for game-over text.
          4. A tiny separate image classifier (CNN) trained on a handful of
             "alive" vs "caught" screenshots you collect yourself.
        """
        return False


# ==============================================================================
# 5. CALIBRATION HELPER (run this once, standalone, to find CAPTURE_REGION)
# ==============================================================================

def calibrate_capture_region(seconds=10):
    """
    Prints your live mouse position for `seconds` seconds so you can hover
    over the top-left and bottom-right corners of the Granny window and read
    off the pixel coordinates to fill into CAPTURE_REGION.
    """
    import pyautogui  # only needed for this calibration helper
    print(f"Move your mouse to the corners of the game window. Reporting position for {seconds}s...")
    end_time = time.time() + seconds
    while time.time() < end_time:
        x, y = pyautogui.position()
        print(f"\rMouse position: x={x:4d}, y={y:4d}", end="")
        time.sleep(0.1)
    print("\nDone. Use top-left (x,y) as 'top'/'left' and compute width/height "
          "from the bottom-right corner.")


# ==============================================================================
# 6. TRAINING ENTRY POINT (Stable-Baselines3 PPO with CNN policy)
# ==============================================================================

# Path to the saved model. If this file exists, training RESUMES from it.
# If it doesn't exist yet, a fresh PPO model is created instead.
MODEL_PATH = "granny_ppo_final.zip"

# How many NEW timesteps to train for in this run (not a cumulative total -
# see note on reset_num_timesteps below).
TIMESTEPS_THIS_RUN = 200_000


def make_env():
    """Factory function required by SB3's vectorized env wrappers."""
    return GrannyEnv()


def build_vec_env():
    """Builds the same vec-env stack every time, so a loaded model always
    sees an observation/action space identical to the one it was trained on."""
    env = DummyVecEnv([make_env])
    # Stack the last 4 frames so the agent can infer motion/velocity from a
    # sequence of static images (same trick used for Atari DQN/PPO agents).
    env = VecFrameStack(env, n_stack=4)
    # SB3's CnnPolicy expects channel-first tensors (C, H, W); our env
    # produces channel-last (H, W, C), so this wrapper transposes for us.
    env = VecTransposeImage(env)
    return env


if __name__ == "__main__":

    # Uncomment this line once, run the script, and use the printed coordinates
    # to fill in CAPTURE_REGION above. Then comment it back out.
    # calibrate_capture_region(); exit()

    env = build_vec_env()

    # OPTIONAL sanity check (uncomment to validate the raw env API before
    # wrapping - note this WILL send real keypresses/mouse movement, so make
    # sure the game window is focused first):
    # from stable_baselines3.common.env_checker import check_env
    # check_env(GrannyEnv())

    # -- Give yourself time to alt-tab into the game -----------------------
    print("Starting in 5 seconds - switch focus to the Granny window now...")
    time.sleep(5)

    # -- Load an existing model to continue training, or start fresh -------
    if os.path.exists(MODEL_PATH):
        print(f"Found existing model at '{MODEL_PATH}' - resuming training from it.")
        model = PPO.load(
            MODEL_PATH,
            env=env,
            device="auto",
            # NOTE: if you change hyperparameters like learning_rate, clip_range,
            # etc. between runs, pass them here via custom_objects, e.g.:
            # custom_objects={"learning_rate": 1e-4, "clip_range": 0.15},
            tensorboard_log="./granny_tensorboard/",
        )
    else:
        print(f"No existing model found at '{MODEL_PATH}' - starting a fresh PPO model.")
        model = PPO(
            "CnnPolicy",
            env,
            verbose=1,
            learning_rate=2.5e-4,
            n_steps=512,          # rollout length before each update; lower if capture is slow
            batch_size=64,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,        # encourage exploration - useful early on in a maze-like game
            tensorboard_log="./granny_tensorboard/",
            device="auto",        # uses GPU automatically if available
        )

    # Periodically checkpoint the model in case the game crashes mid-training.
    # reset_num_timesteps=False (below) keeps model.num_timesteps accumulating
    # across runs, so these checkpoint filenames won't collide with earlier ones.
    checkpoint_callback = CheckpointCallback(
        save_freq=5000,
        save_path="./checkpoints/",
        name_prefix="granny_ppo",
    )

    try:
        model.learn(
            total_timesteps=TIMESTEPS_THIS_RUN,
            callback=checkpoint_callback,
            # Critical for resuming: False keeps the internal timestep counter
            # (used for tensorboard logs and any LR/clip-range schedules)
            # continuing from where the loaded model left off, instead of
            # restarting it at 0. It does NOT affect the replay/rollout data
            # itself - PPO is on-policy, so training always starts from fresh
            # rollouts collected by the current policy either way.
            reset_num_timesteps=False,
        )
    except KeyboardInterrupt:
        print("Training interrupted by user - saving current model...")
    finally:
        model.save(MODEL_PATH.replace(".zip", ""))  # SB3 appends .zip automatically
        env.close()
        print(f"Model saved to {MODEL_PATH} (total timesteps so far: {model.num_timesteps})")