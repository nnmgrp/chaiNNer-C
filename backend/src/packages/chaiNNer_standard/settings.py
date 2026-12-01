from __future__ import annotations

import psutil

from api import DropdownSetting, NumberSetting, ToggleSetting
from nodes.impl.finish_notify import (
    KEY_ENABLED,
    KEY_REPEAT,
    KEY_SOUND,
    KEY_TOAST,
    available_sounds,
)
from nodes.impl.result_cache import ENABLED, SIZE_MIB, default_size_mib

from . import package

package.add_setting(
    ToggleSetting(
        label="Result Cache",
        key=ENABLED,
        description=(
            "Keeps the outputs of nodes that always give the same result for the same"
            " inputs (Load Image, filters, resizes and the like) in memory between runs,"
            " so running a chain again computes only what changed. A change applies at"
            " the next run; turning it off empties the cache."
        ),
        default=True,
    )
)

package.add_setting(
    NumberSetting(
        label="Result Cache Size (MiB)",
        key=SIZE_MIB,
        description=(
            "How much memory the Result Cache may use. When it is full, the least"
            " recently used outputs go first, and an output larger than an eighth of"
            " this size is not kept. Default: the smaller of 2 GiB and 10 % of this"
            f" computer's RAM ({default_size_mib()} MiB here). A smaller size applies"
            " at the next run."
        ),
        default=default_size_mib(),
        min=1,
        max=psutil.virtual_memory().total >> 20,
    )
)

package.add_setting(
    ToggleSetting(
        label="Completion Notification",
        key=KEY_ENABLED,
        description=(
            "Play a sound when a whole chain finishes, so you notice it after"
            " stepping away. Individual node previews do not notify."
        ),
        default=True,
    )
)

package.add_setting(
    DropdownSetting(
        label="Notification Sound",
        key=KEY_SOUND,
        description=(
            "The WAV to play when the chain finishes. 'System beep' uses the"
            " Windows warning sound if no file is chosen."
        ),
        options=available_sounds(),
        default=(
            "notify.wav"
            if any(o["value"] == "notify.wav" for o in available_sounds())
            else ""
        ),
    )
)

package.add_setting(
    NumberSetting(
        label="Notification Repeats",
        key=KEY_REPEAT,
        description="How many times to play the completion sound.",
        default=3,
        min=1,
        max=10,
    )
)

package.add_setting(
    ToggleSetting(
        label="Windows Notification",
        key=KEY_TOAST,
        description=(
            "Also show a Windows toast with the completion message when the chain"
            " finishes."
        ),
        default=True,
    )
)
