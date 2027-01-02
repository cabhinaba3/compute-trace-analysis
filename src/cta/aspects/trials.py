"""Logs which trials an aspect leaves out."""

from __future__ import annotations

from collections.abc import Sequence

from cta import log
from cta import models


def log_skipped(
    logger: log.EventLogger,
    group: models.TrialGroup,
    trials: Sequence[int],
    reason: str,
) -> None:
    """Logs the trials of a group that an aspect has no values for.

    This is at INFO when the group's other trials do have values, because the
    means then come from fewer trials than the user gave. Without any, the
    report shows that the aspect or the group's values are missing.

    Args:
        logger: The aspect's logger.
        group: The group.
        trials: Indexes of the trials; nothing is logged without any.
        reason: What the trials lack.
    """
    if not trials:
        return
    is_partial = len(trials) < len(group.trials)
    (logger.info if is_partial else logger.debug)(
        "aspect.trials_skipped",
        "trials left out of the means",
        group=group.label,
        trials=list(trials),
        reason=reason,
    )
