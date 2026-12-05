"""When does the expert take over?

TakeoverManager holds the rules shared by every intervention arm (B, C, R, D), so only the
trigger differs between arms: a takeover lasts up to `max_len` steps, then a `cooldown`
of policy steps, at most `max_per_ep` takeovers per episode.

Triggers implemented so far: none (arm A). B (rule), C (uncertainty) and R (random from
C's schedule) come on day 2 and plug into the same `fires(ctx)` interface.
"""

from __future__ import annotations


class TakeoverManager:
    def __init__(self, max_len: int = 15, cooldown: int = 5, max_per_ep: int = 2):
        self.max_len, self.cooldown, self.max_per_ep = max_len, cooldown, max_per_ep
        self.reset_episode()

    def reset_episode(self):
        self.active = False
        self.length = 0
        self.count = 0
        self.cooldown_left = 0
        self.lengths = []  # lengths of this episode's takeovers (R copies these from C)

    @property
    def can_start(self) -> bool:
        return not self.active and self.cooldown_left == 0 and self.count < self.max_per_ep

    def step(self, trigger_fires: bool) -> tuple[bool, bool]:
        """Call once per env step. Returns (expert_in_control, takeover_started_now)."""
        if self.active:
            if self.length < self.max_len:
                self.length += 1
                self.lengths[-1] = self.length
                return True, False
            self.active = False
            self.cooldown_left = self.cooldown
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            return False, False
        if trigger_fires and self.count < self.max_per_ep:
            self.active, self.length = True, 1
            self.count += 1
            self.lengths.append(1)
            return True, True
        return False, False


class Trigger:
    name = "base"

    def reset_episode(self, episode: int):
        pass

    def fires(self, ctx: dict) -> bool:
        """ctx: obs, t (step in episode), episode, signals, policy_action, expert (object)."""
        raise NotImplementedError


class NoTrigger(Trigger):
    name = "none"

    def fires(self, ctx):
        return False


def make_trigger(cfg: dict) -> Trigger:
    kind = cfg.get("type", "none")
    if kind == "none":
        return NoTrigger()
    raise NotImplementedError(f"trigger '{kind}' comes on day 2")
