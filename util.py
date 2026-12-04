import multiprocessing as mp

import numpy as np


class SharedState:
    """Shared process state for the continuous phase-coded SSVEP task."""

    MAX_TARGETS = 9
    EEG_CHANNELS = 9
    STATE_BASE_COLUMNS = [
        "frame_idx",
        "condition_m",
        "true_label",
        "target_phase_rad",
        "predict_label",
        "is_training",
        "start_predict",
        "current_freq",
        "cue_elapsed_sec",
        "cue_duration_sec",
        "paradigm_mode",
        "cue_position",
        "phase_label_at_position_1",
        "phase_label_at_position_2",
    ]
    STATE_COLUMNS = STATE_BASE_COLUMNS + [
        f"intensity_{i}" for i in range(1, MAX_TARGETS + 1)
    ]

    def __init__(
        self,
        window_size: int = 104,
        frequency: float = 10.0,
        fs: int = 2000,
        task_m: int = 4,
        paradigm_mode: str = "active",
        online: bool = True,
        block_count: int = 3,
        cue_duration_min: float = 3.0,
        cue_duration_max: float = 5.0,
        min_samples_per_class: int = 10,
        training_skip_after_cue_ms: float = 1000.0,
        update_stride: int = 20,
        fusion_window_edges: int = 1,
        min_decode_interval_ms: float = 0.0,
        debug_decoder: bool = True,
    ):
        if task_m != 4 or paradigm_mode != "active":
            raise ValueError("Only the active four-target paradigm is supported")
        if cue_duration_min <= 0 or cue_duration_max < cue_duration_min:
            raise ValueError("Invalid cue duration range")
        if training_skip_after_cue_ms < 0:
            raise ValueError("training_skip_after_cue_ms must be non-negative")

        self.window_size = mp.Value("i", int(window_size))
        self.fs = mp.Value("i", int(fs))
        self.frequency = mp.Value("f", float(frequency))
        self.current_freq = self.frequency
        self.task_m = mp.Value("i", int(task_m))
        self.paradigm_mode = paradigm_mode
        self.online = mp.Value("b", bool(online))
        self.block_count = mp.Value("i", int(block_count))
        self.cue_duration_min = mp.Value("f", float(cue_duration_min))
        self.cue_duration_max = mp.Value("f", float(cue_duration_max))
        self.min_samples_per_class = mp.Value("i", int(min_samples_per_class))
        self.training_skip_after_cue_ms = mp.Value(
            "d", float(training_skip_after_cue_ms)
        )
        self.update_stride = mp.Value("i", int(update_stride))
        self.fusion_window_edges = mp.Value("i", int(fusion_window_edges))
        self.min_decode_interval_ms = mp.Value("d", float(min_decode_interval_ms))
        self.debug_decoder = mp.Value("b", bool(debug_decoder))

        self.is_running = mp.Value("b", True)
        self.recorder_ready = mp.Value("b", False)
        self.start_requested = mp.Value("b", False)
        self.is_training = mp.Value("b", False)
        self.start_predict = mp.Value("b", False)

        self.frame_idx = mp.Value("i", 0)
        self.true_label = mp.Value("i", 0)
        self.target_phase = mp.Value("f", 0.0)
        self.predict_label = mp.Value("i", 0)
        self.cue_elapsed_sec = mp.Value("f", 0.0)
        self.cue_duration_sec = mp.Value("f", 0.0)
        self.cue_position = mp.Value("i", 0)
        self.phase_label_at_position_1 = mp.Value("i", 0)
        self.phase_label_at_position_2 = mp.Value("i", 0)
        self.stimulus_intensity = mp.Value("f", 0.0)
        self.intensities = mp.Array("f", self.MAX_TARGETS)

        self.state_width = len(self.STATE_COLUMNS)
        self.buff_width = self.EEG_CHANNELS + self.state_width
        # Four windows gives the centered-edge decoder enough history and slack.
        self.buff_len = max(int(window_size) * 4, int(window_size) + 8)
        self.buff_data = mp.Array("f", self.buff_len * self.buff_width)
        self.buff_idx = mp.Value("i", 0)

    @classmethod
    def state_columns(cls, task_m: int):
        return cls.STATE_BASE_COLUMNS + [
            f"intensity_{i}" for i in range(1, int(task_m) + 1)
        ]

    def get_state_vector(self):
        vals = [
            float(self.frame_idx.value),
            float(self.task_m.value),
            float(self.true_label.value),
            float(self.target_phase.value),
            float(self.predict_label.value),
            float(self.is_training.value),
            float(self.start_predict.value),
            float(self.frequency.value),
            float(self.cue_elapsed_sec.value),
            float(self.cue_duration_sec.value),
            float(self.paradigm_mode == "passive"),
            float(self.cue_position.value),
            float(self.phase_label_at_position_1.value),
            float(self.phase_label_at_position_2.value),
        ]
        vals.extend(float(v) for v in self.intensities[:])
        return np.asarray(vals, dtype=np.float32)
