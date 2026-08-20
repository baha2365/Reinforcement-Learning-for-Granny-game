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
5. Exploration reward shaping (stuck detection, movement reward, novelty
   bonus for new-looking areas) is implemented in `_compute_step_reward()`.
   Tune the REWARD SHAPING constants near the top using render()'s debug
   overlay. `_detect_game_over()` is still a stub - implement it once you're
   ready to also penalize/end episodes on the jumpscare/caught screen.
================================================================================
"""

import os
import time
import random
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

# --------------------------------------------------------------------------
# REWARD SHAPING - "explore the house without getting stuck"
# --------------------------------------------------------------------------
# These thresholds are STARTING POINTS, not tuned values. Motion score is a
# mean-pixel-difference number with no fixed "correct" scale for your
# specific capture resolution/lighting - use render() (it now overlays these
# numbers) to watch live values while you walk into a wall on purpose and
# while you walk through open space, then adjust the thresholds to match
# what you actually observe.
MOVEMENT_ACTIONS = {0, 1, 2, 3}    # W, S, A, D - actions where "no visual change" implies a wall/prop collision
STUCK_MOTION_THRESHOLD = 2.0       # mean abs pixel diff (0-255 scale) below this = "didn't visibly move"
STUCK_PATIENCE = 15                # consecutive stuck steps tolerated before an automatic recovery maneuver fires
STUCK_STEP_PENALTY = -1.0          # penalty applied EVERY step the agent is currently considered stuck
TIME_PENALTY = -0.01               # small constant per-step cost, discourages idling/dawdling
MOVEMENT_REWARD_SCALE = 50.0       # motion_score is divided by this and clipped to [0, 1] for the movement bonus
NOVELTY_COEFF = 1.0                # scales the count-based "new looking area" exploration bonus
NOVELTY_HASH_SIZE = 8              # perceptual hash is NOVELTY_HASH_SIZE x NOVELTY_HASH_SIZE bits
RECOVERY_BACK_UP_TIME = 0.4        # seconds to hold 'S' during the scripted un-stick maneuver
RECOVERY_TURN_PIXELS = 300         # mouse-look turn (pixels) during the un-stick maneuver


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

    def recovery_maneuver(self, back_up_time=RECOVERY_BACK_UP_TIME, turn_pixels=RECOVERY_TURN_PIXELS):
        """
        Scripted 'un-stick' sequence: back away from whatever we walked into,
        then turn to face a (randomly chosen) different direction.

        This is deliberately NOT part of the policy's action space - it's a
        hard-coded safety behavior the environment triggers on the agent's
        behalf. Unlike Atari, Granny's world persists across our reset() calls
        (we have no way to teleport the agent away from a wall), so without
        this the agent could get physically wedged against an obstacle for
        the rest of training with no way to learn its way out.
        """
        pydirectinput.keyDown("s")
        time.sleep(back_up_time)
        pydirectinput.keyUp("s")

        turn_direction = random.choice([-1, 1])
        pydirectinput.moveRel(turn_direction * turn_pixels, 0)


# ==============================================================================
# 3B. EXPLORATION REWARD HELPER - count-based novelty bonus
# ==============================================================================

class NoveltyTracker:
    """
    Count-based exploration bonus using perceptual (average) hashing of frames.

    Each observation is reduced to a coarse black/white "fingerprint" that
    captures the rough visual shape of whatever the agent is currently
    looking at, ignoring minor lighting/noise differences. We keep a count of
    how many times each fingerprint has been seen; the reward bonus is
    `coeff / sqrt(count)` - a classic count-based exploration bonus (see Tang
    et al., 2017, "#Exploration: A Study of Count-Based Exploration for Deep
    RL", which uses this exact hashing trick for image observations).

    Walking into a visually new part of the house gives a large one-off
    reward. Lingering in - or repeatedly returning to - the same spot drives
    that bonus toward zero fast, which is what pushes the agent to keep
    moving room to room instead of pacing back and forth in one place.
    """

    def __init__(self, hash_size=NOVELTY_HASH_SIZE, coeff=NOVELTY_COEFF, max_entries=200_000):
        self.hash_size = hash_size
        self.coeff = coeff
        self.max_entries = max_entries
        self.counts = {}

    def _hash_frame(self, frame):
        gray = frame if frame.shape[-1] == 1 else cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (self.hash_size, self.hash_size), interpolation=cv2.INTER_AREA)
        bits = (small > small.mean()).astype(np.uint8).flatten()
        return bits.tobytes()

    def bonus(self, frame):
        h = self._hash_frame(frame)
        if h not in self.counts and len(self.counts) >= self.max_entries:
            # Cheap protection against unbounded memory growth on very long
            # runs - once full, treat any further brand-new hash as "seen once"
            # rather than growing the dict further.
            return self.coeff  # coeff / sqrt(1)

        count = self.counts.get(h, 0) + 1
        self.counts[h] = count
        return self.coeff / np.sqrt(count)

    # NOTE: counts intentionally persist ACROSS episodes, not just within one.
    # "Novel" should mean novel to the agent's whole training history - if we
    # reset counts every episode, the starting room would look "brand new"
    # and get re-rewarded every single time the agent resets.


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
        self.novelty_tracker = NoveltyTracker()  # persists across episodes - see class docstring

        self.frame_delay = frame_delay
        self.max_episode_steps = max_episode_steps
        self.current_step = 0

        # Exploration/stuck-detection state, refreshed each episode in reset()
        self.prev_obs = None
        self.stuck_counter = 0

        # Debug values from the most recent step, purely for render() overlay
        self._last_motion_score = 0.0
        self._last_reward_breakdown = {}

    # -- core Gym API -----------------------------------------------------

    def step(self, action):
        # 1. Execute the chosen action in the game
        self.controller.do(action)

        # 2. Let the game simulate/render the effect of that action
        time.sleep(self.frame_delay)

        # 3. Observe the resulting state
        obs = self.capturer.grab()

        # 4. Reward + termination (see _compute_step_reward for the full
        #    exploration / stuck-detection / novelty logic)
        reward, terminated = self._compute_step_reward(obs, action)

        # 5. If we've been stuck too many consecutive steps, run a scripted
        #    recovery maneuver and re-observe, so the observation we return
        #    (and use as next step's "previous frame") reflects reality.
        recovery_triggered = False
        if not terminated and self.stuck_counter >= STUCK_PATIENCE:
            recovery_triggered = True
            self.controller.recovery_maneuver()
            self.stuck_counter = 0
            obs = self.capturer.grab()

        self.prev_obs = obs
        self.current_step += 1
        truncated = self.current_step >= self.max_episode_steps

        info = {
            "stuck_counter": self.stuck_counter,
            "motion_score": self._last_motion_score,
            "recovery_triggered": recovery_triggered,
        }
        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Release any keys that might still be held from the previous episode
        self.controller.release_all()
        self.current_step = 0
        self.stuck_counter = 0

        # TODO: Trigger an actual in-game restart here, e.g.:
        #   - press a "new game" hotkey you've bound
        #   - wait out a death/respawn animation
        #   - click a "Play Again" button location with pydirectinput.click(x, y)
        # For now we just pause briefly to let the game settle.
        # NOTE: since this doesn't actually reset Granny's world, and reward
        # is now tied to real exploration, expect episodes to just pick up
        # wherever the agent physically is when max_episode_steps truncates -
        # that's fine for PPO (treat it like a continuing task with periodic
        # truncation), but it's worth implementing a real restart eventually.
        time.sleep(1.0)

        obs = self.capturer.grab()
        self.prev_obs = obs
        info = {}
        return obs, info

    def render(self):
        # Pops up a debug window showing exactly what the agent "sees", plus
        # the live reward-shaping numbers - useful for tuning the thresholds
        # in the REWARD SHAPING config block at the top of this file.
        frame = self.capturer.grab()
        display = cv2.resize(frame, (336, 336), interpolation=cv2.INTER_NEAREST)
        if display.shape[-1] == 1:
            display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)

        lines = [
            f"motion_score: {self._last_motion_score:.2f}",
            f"stuck_counter: {self.stuck_counter}/{STUCK_PATIENCE}",
        ]
        for key, val in self._last_reward_breakdown.items():
            lines.append(f"{key}: {val:.3f}")

        for i, line in enumerate(lines):
            cv2.putText(display, line, (6, 18 + i * 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)

        cv2.imshow("GrannyEnv - Agent Observation", display)
        cv2.waitKey(1)

    def close(self):
        self.controller.release_all()
        self.capturer.close()
        cv2.destroyAllWindows()

    # -- reward / termination -----------------------------------------------

    def _frame_motion_score(self, prev_frame, curr_frame):
        """Mean absolute pixel difference between two frames (0-255 scale).
        A crude but effective proxy for 'did the world visibly change' - i.e.
        did we actually move, or did we just walk into a wall/prop and stay
        put while still holding a movement key."""
        prev_gray = prev_frame if prev_frame.shape[-1] == 1 else cv2.cvtColor(prev_frame, cv2.COLOR_RGB2GRAY)
        curr_gray = curr_frame if curr_frame.shape[-1] == 1 else cv2.cvtColor(curr_frame, cv2.COLOR_RGB2GRAY)
        diff = np.abs(curr_gray.astype(np.int16) - prev_gray.astype(np.int16))
        return float(np.mean(diff))

    def _compute_step_reward(self, obs, action):
        """
        Reward shaping for milestone 1: "walk around the house freely,
        move room to room, don't get stuck."

        Components, in order:
          1. Game-over check (still a stub - see _detect_game_over) - large
             penalty and ends the episode outright when it fires.
          2. Small constant time penalty - discourages idling.
          3. Either a STUCK penalty (movement key held but the screen barely
             changed -> walked into something) or a MOVEMENT reward
             (proportional to how much the world visibly changed).
          4. A count-based NOVELTY bonus for visiting visually new-looking
             areas (see NoveltyTracker) - this is what specifically rewards
             "go room by room" rather than just "move a lot in one spot".
        """
        terminated = self._detect_game_over(obs)
        if terminated:
            self._last_motion_score = 0.0
            self._last_reward_breakdown = {"game_over_penalty": -10.0}
            return -10.0, True

        motion_score = self._frame_motion_score(self.prev_obs, obs)
        self._last_motion_score = motion_score

        breakdown = {"time_penalty": TIME_PENALTY}
        reward = TIME_PENALTY

        is_movement_action = action in MOVEMENT_ACTIONS
        if is_movement_action and motion_score < STUCK_MOTION_THRESHOLD:
            # Held a movement key but the world barely changed -> collision.
            self.stuck_counter += 1
            breakdown["stuck_penalty"] = STUCK_STEP_PENALTY
            reward += STUCK_STEP_PENALTY
        else:
            self.stuck_counter = 0
            # Reward scales with how much the world visibly changed, capped
            # so rapid mouse-look spinning or circling can't farm huge reward
            # just by maximizing pixel churn.
            movement_reward = float(np.clip(motion_score / MOVEMENT_REWARD_SCALE, 0.0, 1.0))
            breakdown["movement_reward"] = movement_reward
            reward += movement_reward

        novelty_bonus = self.novelty_tracker.bonus(obs)
        breakdown["novelty_bonus"] = novelty_bonus
        reward += novelty_bonus

        self._last_reward_breakdown = breakdown
        return reward, False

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