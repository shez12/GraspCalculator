"""RL-Games AlgoObserver & checkpoint state hook for Online Object-Centric cAMP."""

from __future__ import annotations

import functools
from rl_games.common.algo_observer import AlgoObserver


class CAMPAlgoObserver(AlgoObserver):
    """Updates ObjectCentricCAMPDiscriminator after each rollout epoch and logs metrics."""

    def __init__(self, env, n_updates: int = 3, batch_size: int = 512):
        super().__init__()
        raw = getattr(env, "unwrapped", env)
        self.camp_runner = getattr(raw, "_camp_runner", None)
        self.n_updates = int(n_updates)
        self.batch_size = int(batch_size)
        self.algo = None
        self.writer = None
        self.latest_stats: dict[str, float] = {}

    def after_init(self, algo):
        self.algo = algo
        self.writer = algo.writer
        if self.camp_runner is None:
            return

        # Hook checkpoint save/restore so discriminator weights travel inside model.pth
        if not getattr(algo, "_camp_ckpt_hooked", False):
            orig_get = algo.get_full_state_weights
            orig_set = algo.set_full_state_weights
            runner = self.camp_runner

            @functools.wraps(orig_get)
            def wrapped_get(*args, **kwargs):
                state = orig_get(*args, **kwargs)
                state["camp_disc_state_dict"] = runner.disc.state_dict()
                state["camp_disc_opt_state_dict"] = runner.optimizer.state_dict()
                return state

            @functools.wraps(orig_set)
            def wrapped_set(weights, *args, **kwargs):
                if isinstance(weights, dict) and "camp_disc_state_dict" in weights:
                    try:
                        runner.disc.load_state_dict(weights["camp_disc_state_dict"])
                        print("[camp_observer] Restored cAMP discriminator weights from checkpoint.", flush=True)
                    except RuntimeError as e:
                        print(
                            "[camp_observer] WARNING: checkpoint camp_disc_state_dict shape mismatch "
                            f"({e}); keeping bank's prewarmed discriminator (policy weights still load).",
                            flush=True,
                        )
                if (
                    isinstance(weights, dict)
                    and "camp_disc_opt_state_dict" in weights
                    and kwargs.get("set_epoch", True)
                ):
                    runner.optimizer.load_state_dict(weights["camp_disc_opt_state_dict"])
                return orig_set(weights, *args, **kwargs)

            algo.get_full_state_weights = wrapped_get
            algo.set_full_state_weights = wrapped_set
            algo._camp_ckpt_hooked = True

    def after_steps(self):
        if self.camp_runner is None or self.n_updates <= 0:
            return
        self.latest_stats = self.camp_runner.update_discriminator(
            n_updates=self.n_updates,
            batch_size=self.batch_size,
        )

    def after_print_stats(self, frame, epoch_num, total_time):
        if self.writer is None or not self.latest_stats:
            return
        for key, val in self.latest_stats.items():
            self.writer.add_scalar(f"camp/{key}", float(val), frame)
