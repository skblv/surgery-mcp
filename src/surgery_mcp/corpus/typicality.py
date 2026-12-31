"""Judge whether a clip, a phase, or a whole procedure was done in a typical way.

"Typical" has no single meaning, so a report applies several definitions and
keeps them apart. Every definition carries the sense in which it calls
something typical, its rule in plain words, a verdict, and the counts behind
the verdict. The comparison group is always the other procedures: a procedure
is never compared with itself.

Verdicts come from two kinds of rule. Where the judged material either is or
is not found elsewhere (an action, an amount of it, a matching stretch, a phase
order), the verdict follows the share of the other procedures in which it is
found. Where the material can only be more or less like the rest (a duration,
a division of time), it follows the share of the other procedures that are
further from the rest than the judged one. Both use the same two thresholds.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from surgery_mcp.corpus.datasets import Dataset
from surgery_mcp.corpus.similarity import SimilarityIndex, normalise_rows
from surgery_mcp.corpus.store import IDLE_VERB, Corpus, dominant_value

RANDOM_SEED = 42

# Verdicts, mildest first, and the shares of the other procedures below which the stricter ones apply.
VERDICTS = ("typical", "somewhat unusual", "unusual")
UNUSUAL_SHARE = 0.1
SOMEWHAT_UNUSUAL_SHARE = 0.3

# An action shapes a verdict when it is active for this share of the judged clip or phase.
MAIN_ACTION_SHARE = 0.25
# Shorter actions than this are left out of a report unless nothing longer exists.
MIN_ACTION_SECONDS = 2
MAX_REPORTED_ACTIONS = 6
MAX_USUAL_ACTIONS = 4
MAX_UNCOMMON_ACTIONS = 5
MAX_ABSENT_ACTIONS = 3

# Another stretch has "as much" of an action from this share of the judged amount on.
AS_MUCH_SHARE = 0.75

# Two stretches match closely from this similarity on; similarity runs from 0 to 1.
CLOSE_MATCH_SIMILARITY = 0.7
CLOSE_MATCH_COUNT = 3
# Clips of other procedures shown for an action they perform in place of a rare one.
EXAMPLE_CLIP_COUNT = 2
# A window belongs to a phase when at least this share of it lies in the phase.
PHASE_MAJORITY_SHARE = 0.5
# Stretches drawn from the other procedures to show how well an ordinary one is matched.
ORDINARY_STRETCH_COUNT = 1000

# An action counts as common when this share of the other procedures perform it.
COMMON_SHARE = 0.7
# Share-of-time differences smaller than this are not worth reporting.
NOTABLE_SHARE_DIFFERENCE = 0.05
MAX_REPORTED_DIFFERENCES = 6

TYPICAL_FROM = f"{SOMEWHAT_UNUSUAL_SHARE:.0%}"
UNUSUAL_BELOW = f"{UNUSUAL_SHARE:.0%}"
TYPICAL_TAIL = f"{SOMEWHAT_UNUSUAL_SHARE / 2:.0%}"
UNUSUAL_TAIL = f"{UNUSUAL_SHARE / 2:.0%}"

Scope = Literal["clip", "phase", "procedure"]
DefinitionName = Literal["actions", "amount", "pattern", "mix", "duration", "order", "phases"]


@dataclass(frozen=True)
class Definition:
    """One way of deciding what counts as typical.

    The wording leaves two things to the dataset: ``{phase}`` stands for what
    it calls a unit of its workflow, and ``{action_meaning}`` for what one of
    its actions is.

    Attributes:
        name: Short name the definition is chosen by.
        sense: What "typical" means under it, as a clause that completes
            "typical in the sense that ...".
        rule: When the judged material counts as typical or unusual under it.
    """

    name: DefinitionName
    sense: str
    rule: str

    def judged(self, dataset: Dataset, verdict: str, **facts: object) -> dict:
        """Report the outcome of applying the definition.

        Args:
            dataset: The dataset the judged material belongs to, which supplies the wording.
            verdict: One of ``VERDICTS``.
            **facts: The counts behind the verdict.

        Returns:
            The definition's wording, the verdict, and the facts.
        """
        wording = {"phase": dataset.phase_word, "action_meaning": dataset.action_meaning}
        return {
            "name": self.name,
            "typical_if": self.sense.format(**wording),
            "rule": self.rule.format(**wording),
            "verdict": verdict,
            **facts,
        }


CLIP_ACTIONS = Definition(
    name="actions",
    sense="other surgeons perform the same actions in this {phase}",
    rule=(
        "An action is {action_meaning}; a main action is active for at least a quarter of the clip. The clip "
        "counts as typical when every main action is performed during the same {phase} in at least "
        f"{TYPICAL_FROM} of the other procedures, and as unusual when one of them is performed in fewer than "
        f"{UNUSUAL_BELOW}."
    ),
)
CLIP_AMOUNT = Definition(
    name="amount",
    sense="other surgeons keep at these actions for as long",
    rule=(
        f"The clip counts as typical when, for every main action, at least {TYPICAL_FROM} of the other procedures "
        "have a stretch of the same length in the same {phase} with at least three quarters as much of that "
        f"action, and as unusual when fewer than {UNUSUAL_BELOW} do."
    ),
)
CLIP_PATTERN = Definition(
    name="pattern",
    sense="other procedures contain a stretch that closely matches this one",
    rule=(
        f"The clip counts as typical when at least {TYPICAL_FROM} of the other procedures contain a stretch of the "
        "same length in the same {phase} with nearly the same actions, in nearly the same proportions and order, "
        f"and as unusual when fewer than {UNUSUAL_BELOW} do."
    ),
)
PHASE_ACTIONS = Definition(
    name="actions",
    sense="other surgeons rely on the same main actions in this {phase}",
    rule=(
        "An action is {action_meaning}; a main action is active for at least a quarter of the {phase}. The "
        "{phase} counts as typical when every main action is performed during this {phase} in at least "
        f"{TYPICAL_FROM} of the other procedures, and as unusual when one of them is performed in fewer than "
        f"{UNUSUAL_BELOW}."
    ),
)
PHASE_MIX = Definition(
    name="mix",
    sense="other surgeons divide the time in this {phase} among actions in a similar way",
    rule=(
        "Every procedure's {phase} is described by the share of its time spent on each action. The {phase} counts "
        f"as typical unless that division is among the {TYPICAL_FROM} least like the other procedures, and as "
        f"unusual when it is among the {UNUSUAL_BELOW} least like them."
    ),
)
PHASE_DURATION = Definition(
    name="duration",
    sense="the {phase} takes other surgeons about as long",
    rule=(
        f"The {{phase}} counts as typical unless it is among the {TYPICAL_TAIL} shortest or the {TYPICAL_TAIL} "
        f"longest, and as unusual when it is among the {UNUSUAL_TAIL} shortest or longest."
    ),
)
VIDEO_DURATION = Definition(
    name="duration",
    sense="the operation takes other surgeons about as long",
    rule=(
        f"The procedure counts as typical unless it is among the {TYPICAL_TAIL} shortest or the {TYPICAL_TAIL} "
        f"longest, and as unusual when it is among the {UNUSUAL_TAIL} shortest or longest."
    ),
)
VIDEO_ORDER = Definition(
    name="order",
    sense="other surgeons go through the {phase}s in the same order",
    rule=(
        f"The procedure counts as typical when at least {TYPICAL_FROM} of the others go through the same "
        f"{{phase}}s in the same order, and as unusual when fewer than {UNUSUAL_BELOW} do."
    ),
)
VIDEO_PHASES = Definition(
    name="phases",
    sense="other surgeons divide the operating time among the {phase}s in a similar way",
    rule=(
        "Every procedure is described by the share of its time spent in each {phase}. The procedure counts as "
        f"typical unless that division is among the {TYPICAL_FROM} least like the others, and as unusual when it "
        f"is among the {UNUSUAL_BELOW} least like them."
    ),
)
VIDEO_MIX = Definition(
    name="mix",
    sense="other surgeons divide the operating time among actions in a similar way",
    rule=(
        "Every procedure is described by the share of its time spent on each action. The procedure counts as "
        f"typical unless that division is among the {TYPICAL_FROM} least like the others, and as unusual when it "
        f"is among the {UNUSUAL_BELOW} least like them."
    ),
)


def definitions_by_scope(dataset: Dataset) -> dict[Scope, tuple[Definition, ...]]:
    """List the definitions of typical that apply to a dataset, by what they judge.

    Args:
        dataset: The dataset.

    Returns:
        The definitions for a clip, a phase, and a procedure. The order of the
        phases is left out where a procedure does not go through them one
        after another.
    """
    procedure = (VIDEO_DURATION, VIDEO_ORDER, VIDEO_PHASES, VIDEO_MIX)
    if not dataset.phases_in_sequence:
        procedure = tuple(definition for definition in procedure if definition is not VIDEO_ORDER)
    return {
        "clip": (CLIP_ACTIONS, CLIP_AMOUNT, CLIP_PATTERN),
        "phase": (PHASE_ACTIONS, PHASE_MIX, PHASE_DURATION),
        "procedure": procedure,
    }


@dataclass(frozen=True)
class ClipAction:
    """An action found in a judged clip.

    Attributes:
        action_id: The action's class.
        seconds: Seconds of the clip during which it is active.
        phase_id: Phase in which the clip shows it, which is the phase it is compared in.
        is_main: Whether it is active for long enough to shape the verdicts.
    """

    action_id: int
    seconds: int
    phase_id: int
    is_main: bool


def verdict_for_share(share: float) -> str:
    """Turn a share of the other procedures into a verdict.

    Args:
        share: Share of the other procedures in which the judged material is
            found, or which are less like the rest than it is; 0 to 1.

    Returns:
        ``unusual``, ``somewhat unusual``, or ``typical``.
    """
    if share < UNUSUAL_SHARE:
        return "unusual"
    if share < SOMEWHAT_UNUSUAL_SHARE:
        return "somewhat unusual"
    return "typical"


def share_among(count: int, group_size: int) -> float:
    """Express a count as a share of a group.

    Args:
        count: Number of members of the group in which something is found.
        group_size: Size of the group.

    Returns:
        The share, 0 to 1; zero for an empty group, in which nothing is found.
    """
    return count / group_size if group_size else 0.0


def strictest(verdicts: Iterable[str]) -> str:
    """Pick the most severe of several verdicts.

    Args:
        verdicts: Verdicts from ``VERDICTS``.

    Returns:
        The most severe one; ``typical`` when there are none.
    """
    return max(verdicts, key=VERDICTS.index, default=VERDICTS[0])


def keep_definition(report: dict, name: str | None) -> dict:
    """Narrow a report to the one definition of typical that was asked for.

    Args:
        report: A report from ``clip_typicality``, ``phase_typicality``, or ``video_typicality``.
        name: Name of the definition to keep, or ``None`` to keep them all.

    Returns:
        The report with only the chosen definition; its evidence is kept whole.

    Raises:
        ValueError: If the definition does not apply to what the report judges.
    """
    if name is None:
        return report
    chosen = [definition for definition in report["definitions"] if definition["name"] == name]
    if chosen:
        return {**report, "definitions": chosen}
    why_by_name = {skipped["name"]: skipped["why"] for skipped in report.get("not_judged", [])}
    if name in why_by_name:
        raise ValueError(f"this {report['scope']} cannot be judged by '{name}': {why_by_name[name]}")
    available = ", ".join(definition["name"] for definition in report["definitions"])
    raise ValueError(f"this {report['scope']} cannot be judged by '{name}'; choose one of: {available}")


def duration_judgement(seconds: int, others: np.ndarray) -> dict:
    """Place a duration among the durations of the other procedures.

    Args:
        seconds: The duration being judged.
        others: Durations in the other procedures.

    Returns:
        A verdict, the duration, the others' median, and how many of them are
        shorter and longer. A duration is unusual when hardly any of the
        others lie beyond it on one side.
    """
    shorter, longer = int((others < seconds).sum()), int((others > seconds).sum())
    return {
        "verdict": verdict_for_share(2 * min(shorter, longer) / len(others)),
        "seconds": int(seconds),
        "median_seconds_in_others": int(np.median(others)),
        "others_shorter": shorter,
        "others_longer": longer,
        "others_compared": len(others),
    }


def likeness_judgement(likeness_by_video: dict[str, float], video_id: str) -> tuple[str, int]:
    """Judge a procedure by how many others are less like the rest than it is.

    Args:
        likeness_by_video: How much every procedure resembles the others.
        video_id: The judged procedure.

    Returns:
        A verdict and the number of other procedures that are less like the rest.
    """
    others = [likeness for other_id, likeness in likeness_by_video.items() if other_id != video_id]
    less_alike = sum(likeness < likeness_by_video[video_id] for likeness in others)
    return verdict_for_share(less_alike / len(others)), int(less_alike)


def mean_likeness(descriptions_by_video: dict[str, np.ndarray]) -> dict[str, float]:
    """Measure how much each procedure's description resembles those of the others.

    Args:
        descriptions_by_video: One vector per procedure.

    Returns:
        For each procedure, its mean cosine similarity to every other procedure.
    """
    descriptions = normalise_rows(np.array(list(descriptions_by_video.values()), dtype=np.float64))
    similarity = descriptions @ descriptions.T
    np.fill_diagonal(similarity, np.nan)
    return dict(zip(descriptions_by_video, np.nanmean(similarity, axis=1).tolist(), strict=True))


def phase_windows(index: SimilarityIndex, video_id: str, phase_id: int, length: int, stride: int = 1) -> np.ndarray:
    """List the windows of a procedure that mostly lie in one phase.

    Args:
        index: The similarity index.
        video_id: Procedure id.
        phase_id: Phase the windows must mostly lie in.
        length: Window length in seconds.
        stride: Spacing between consecutive window starts.

    Returns:
        Start seconds of the qualifying windows.
    """
    starts = index.window_starts(video_id, length, stride)
    in_phase = np.concatenate([[0], np.cumsum(index.corpus.phase_by_video[video_id] == phase_id)])
    phase_share = (in_phase[starts + length] - in_phase[starts]) / length
    return starts[phase_share >= PHASE_MAJORITY_SHARE]


def fullest_window(active: np.ndarray, length: int) -> tuple[int, int]:
    """Find the window of a given length that holds the most activity.

    Args:
        active: Whether something is active in each second of a procedure.
        length: Window length in seconds.

    Returns:
        The start of the window and its number of active seconds. Of several
        adjacent windows that hold as much, the middle one is returned, so the
        activity sits in the middle of the window. A procedure shorter than
        ``length`` is one window.
    """
    running = np.concatenate([[0], np.cumsum(active)])
    if len(active) <= length:
        return 0, int(running[-1])
    seconds = running[length:] - running[:-length]
    is_fullest = seconds == seconds.max()
    first = int(is_fullest.argmax())
    run_length = int(np.argmin(is_fullest[first:])) or len(is_fullest) - first
    return first + (run_length - 1) // 2, int(seconds.max())


def clip_phase_id(corpus: Corpus, video_id: str, start: int, end: int) -> int:
    """Find the phase a clip is compared in: the phase of the operation that covers most of it.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.
        start: First second of the clip.
        end: Second after the last second of the clip.

    Returns:
        The phase id.

    Raises:
        ValueError: If the whole clip lies outside the operation.
    """
    is_operative = corpus.is_operative_by_video[video_id][start:end]
    if not is_operative.any():
        raise ValueError(f"{video_id} {start}-{end} lies outside the operation, so it cannot be compared")
    return dominant_value(corpus.phase_by_video[video_id][start:end][is_operative])


def clip_actions(corpus: Corpus, video_id: str, start: int, end: int) -> list[ClipAction]:
    """List the actions a clip is made of, longest first.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.
        start: First second of the clip.
        end: Second after the last second of the clip.

    Returns:
        The clip's longest actions. The longest one is always a main action,
        and so is every action active for ``MAIN_ACTION_SHARE`` of the clip.
    """
    presence = corpus.presence_by_video[video_id][start:end]
    phases = corpus.phase_by_video[video_id][start:end]
    seconds = presence.sum(axis=0)
    shortest_reported = min(MIN_ACTION_SECONDS, int(seconds.max()))
    shortest_main = min(MAIN_ACTION_SHARE * (end - start), float(seconds.max()))
    ranked_ids = np.argsort(-seconds, kind="stable")[:MAX_REPORTED_ACTIONS]
    return [
        ClipAction(
            action_id=int(action_id),
            seconds=int(seconds[action_id]),
            phase_id=dominant_value(phases[presence[:, action_id]]),
            is_main=bool(seconds[action_id] >= shortest_main),
        )
        for action_id in ranked_ids
        if seconds[action_id] >= shortest_reported
    ]


def others_performing(corpus: Corpus, other_ids: list[str], phase_id: int | None = None) -> np.ndarray:
    """Count, for every action, the other procedures that perform it.

    Args:
        corpus: The annotated procedures.
        other_ids: The procedures to count over.
        phase_id: Only count performances during this phase; ``None`` counts any phase.

    Returns:
        One count per action class.
    """
    counts = np.zeros(len(corpus.vocabulary.action_components), dtype=np.int64)
    for other_id in other_ids:
        seconds = corpus.activity_seconds_by_video[other_id]
        counts += (seconds.sum(axis=0) if phase_id is None else seconds[phase_id]) > 0
    return counts


def action_in_phase(corpus: Corpus, video_id: str, action_id: int, phase_id: int) -> np.ndarray:
    """Mark the seconds of a procedure in which an action is performed during a phase.

    Args:
        corpus: The annotated procedures.
        video_id: Procedure id.
        action_id: The action.
        phase_id: The phase.

    Returns:
        One flag per second of the procedure.
    """
    return corpus.presence_by_video[video_id][:, action_id] & (corpus.phase_by_video[video_id] == phase_id)


def example_clips(corpus: Corpus, group_ids: list[str], action_id: int, phase_id: int, length: int) -> list[dict]:
    """Pick clips that show an action as the other procedures perform it.

    Args:
        corpus: The annotated procedures.
        group_ids: The procedures to pick from.
        action_id: The action to show.
        phase_id: Phase in which it has to be performed.
        length: Length of the clips in seconds.

    Returns:
        The stretches holding the most of the action, one per procedure, from
        the ``EXAMPLE_CLIP_COUNT`` procedures with the fullest stretch. Many
        procedures tie on a common action, so ties are broken by a fixed
        shuffle that differs from action to action; the same procedures would
        otherwise illustrate everything.
    """
    shuffled_ids = np.random.default_rng([RANDOM_SEED, action_id]).permutation(group_ids).tolist()
    stretches = []
    for video_id in shuffled_ids:
        if corpus.activity_seconds_by_video[video_id][phase_id, action_id] == 0:
            continue
        start, seconds = fullest_window(action_in_phase(corpus, video_id, action_id, phase_id), length)
        end = min(start + length, corpus.duration_by_video[video_id])
        stretches.append({"video_id": video_id, "start": start, "end": end, "seconds": seconds})
    fullest = sorted(stretches, key=lambda stretch: -stretch["seconds"])[:EXAMPLE_CLIP_COUNT]
    return [{name: stretch[name] for name in ("video_id", "start", "end")} for stretch in fullest]


def related_actions(
    corpus: Corpus, action_id: int, phase_id: int, performing: np.ndarray, group_ids: list[str], length: int
) -> list[dict]:
    """Find what other surgeons do in place of an action few of them perform.

    Two kinds of action are related to the given one: the same task done with
    another instrument (same verb and target), and the same instrument used
    the same way on another structure (same instrument and verb).

    Args:
        corpus: The annotated procedures.
        action_id: The action few others perform.
        phase_id: Phase the action is judged in.
        performing: Number of other procedures performing every action in the phase.
        group_ids: The other procedures that contain the phase.
        length: Length in seconds of the clips that show a related action.

    Returns:
        The most widespread related action of each kind, if at least
        ``SOMEWHAT_UNUSUAL_SHARE`` of the other procedures perform it, with
        clips of other procedures that show it. Nothing where the dataset
        annotates no verb and target, which leaves no way to tell that two
        actions are related.
    """
    vocabulary = corpus.vocabulary
    if not {"verb", "target"} <= set(vocabulary.components):
        return []
    instrument_ids, verb_ids, target_ids = (
        vocabulary.action_component_ids(component) for component in ("instrument", "verb", "target")
    )
    instrument_id, verb_id, target_id = instrument_ids[action_id], verb_ids[action_id], target_ids[action_id]
    if vocabulary.verbs[verb_id] == IDLE_VERB:
        return []
    is_other_action = np.arange(len(vocabulary.action_components)) != action_id
    kinships = {
        "same task, other instrument": (verb_ids == verb_id) & (target_ids == target_id),
        "same instrument and verb, other structure": (instrument_ids == instrument_id) & (verb_ids == verb_id),
    }
    related = []
    for kinship, is_kin in kinships.items():
        candidate_ids = np.flatnonzero(is_kin & is_other_action)
        if not len(candidate_ids):
            continue
        best_id = int(candidate_ids[performing[candidate_ids].argmax()])
        if performing[best_id] >= SOMEWHAT_UNUSUAL_SHARE * len(group_ids):
            related.append(
                {
                    "action": vocabulary.actions[best_id],
                    "relation": kinship,
                    "others_with_it_in_this_phase": int(performing[best_id]),
                    "examples": example_clips(corpus, group_ids, best_id, phase_id, length),
                }
            )
    return related


def action_evidence(corpus: Corpus, other_ids: list[str], action: ClipAction, length: int) -> dict:
    """Count how many other procedures share one action of a clip.

    Args:
        corpus: The annotated procedures.
        other_ids: Every procedure except the judged one.
        action: The action.
        length: Length of the clip in seconds.

    Returns:
        The action, its phase, how many other procedures contain that phase,
        how many perform the action in it, how many keep at it for as long
        within a stretch of the clip's length, how many perform it at all and
        in which phase they mostly do, and what they do in its place when few
        perform it.
    """
    vocabulary = corpus.vocabulary
    action_id, phase_id = action.action_id, action.phase_id
    group_ids = [other_id for other_id in other_ids if corpus.phase_seconds_by_video[other_id][phase_id] > 0]
    performing = others_performing(corpus, group_ids, phase_id)

    needed_seconds = AS_MUCH_SHARE * action.seconds
    with_as_much = 0
    for other_id in group_ids:
        if corpus.activity_seconds_by_video[other_id][phase_id, action_id] < needed_seconds:
            continue
        _, most_seconds = fullest_window(action_in_phase(corpus, other_id, action_id, phase_id), length)
        with_as_much += most_seconds >= needed_seconds

    seconds_by_phase = sum(corpus.activity_seconds_by_video[other_id][:, action_id] for other_id in other_ids)
    anywhere = int(others_performing(corpus, other_ids)[action_id])
    evidence = {
        "action": vocabulary.actions[action_id],
        "seconds": action.seconds,
        "main": action.is_main,
        "phase": vocabulary.phases[phase_id],
        "others_with_this_phase": len(group_ids),
        "others_with_it_in_this_phase": int(performing[action_id]),
        "others_with_as_much": int(with_as_much),
        "others_with_it_anywhere": anywhere,
        "others_mostly_do_it_in": vocabulary.phases[int(seconds_by_phase.argmax())] if anywhere else None,
    }
    if performing[action_id] < SOMEWHAT_UNUSUAL_SHARE * len(group_ids):
        evidence["others_more_often_do"] = related_actions(corpus, action_id, phase_id, performing, group_ids, length)
    return evidence


def pattern_evidence(
    index: SimilarityIndex, clip_description: np.ndarray, phase_id: int, other_ids: list[str], length: int
) -> dict | None:
    """Look for stretches in the other procedures that resemble a clip as a whole.

    Every stretch of the clip's length that mostly lies in the clip's phase is
    a candidate. Stretches drawn from the other procedures are matched in the
    same way to show how well an ordinary stretch of the phase is matched.

    Args:
        index: The similarity index.
        clip_description: Description of the judged clip.
        phase_id: The clip's phase.
        other_ids: Every procedure except the judged one.
        length: Length of the clip in seconds.

    Returns:
        How many other procedures hold a close match, in how many an ordinary
        stretch of the phase has one, and the closest of the close matches,
        best first; ``None`` when no other procedure has a stretch that long
        in the phase.
    """
    starts_by_video = {other_id: phase_windows(index, other_id, phase_id, length) for other_id in other_ids}
    starts_by_video = {other_id: starts for other_id, starts in starts_by_video.items() if len(starts)}
    if not starts_by_video:
        return None

    window_start_df = pd.concat(
        [pd.DataFrame({"video_id": other_id, "start": starts}) for other_id, starts in starts_by_video.items()],
        ignore_index=True,
    )
    ordinary_window_df = window_start_df.sample(
        n=min(ORDINARY_STRETCH_COUNT, len(window_start_df)), random_state=RANDOM_SEED
    )
    ordinary_parts = [
        (other_id, index.describe_windows(other_id, video_window_df["start"].to_numpy(), length))
        for other_id, video_window_df in ordinary_window_df.groupby("video_id")
    ]
    ordinary_descriptions = np.concatenate([descriptions for _, descriptions in ordinary_parts])
    ordinary_source_ids = np.concatenate(
        [np.full(len(descriptions), other_id) for other_id, descriptions in ordinary_parts]
    )

    queries = np.vstack([clip_description, ordinary_descriptions])
    closest_by_video, ordinary_close = {}, np.zeros(len(ordinary_descriptions), dtype=np.int64)
    for other_id, starts in starts_by_video.items():
        scores = queries @ index.describe_windows(other_id, starts, length).T
        best_window = int(scores[0].argmax())
        closest_by_video[other_id] = (int(starts[best_window]), float(scores[0, best_window]))
        ordinary_close += (scores[1:].max(axis=1) >= CLOSE_MATCH_SIMILARITY) & (ordinary_source_ids != other_id)

    ranked = sorted(closest_by_video.items(), key=lambda item: -item[1][1])
    return {
        "others_with_close_match": sum(score >= CLOSE_MATCH_SIMILARITY for _, score in closest_by_video.values()),
        "an_ordinary_stretch_of_this_phase_has_one_in": int(np.median(ordinary_close)),
        "close_matches": [
            {"video_id": other_id, "start": match_start, "end": match_start + length, "similarity": round(score, 2)}
            for other_id, (match_start, score) in ranked[:CLOSE_MATCH_COUNT]
            if score >= CLOSE_MATCH_SIMILARITY
        ],
    }


def clip_typicality(index: SimilarityIndex, video_id: str, start: int, end: int) -> dict:
    """Judge whether a clip is typical for its phase.

    The clip is compared with the same phase of the other procedures by three
    definitions: whether its main actions are performed there at all, whether
    they are kept up for as long, and whether stretches that resemble the
    whole clip exist.

    Args:
        index: The similarity index.
        video_id: Procedure id.
        start: First second of the clip.
        end: Second after the last second of the clip.

    Returns:
        A report with the clip's phase, the size of the comparison group, one
        entry per definition, the clip's actions with the number of other
        procedures that share each, what the others mostly do in this phase,
        and the close matches elsewhere.

    Raises:
        UnknownNameError: If the procedure does not exist.
        ValueError: If the range is invalid, the clip lies outside the operation,
            or no other procedure has the clip's phase.
        NoActivityError: If the clip has no instrument activity.
    """
    corpus = index.corpus
    vocabulary, dataset = corpus.vocabulary, corpus.dataset
    start, end = corpus.require_clip(video_id, start, end)
    length = end - start
    clip_description = index.describe_clip(video_id, start, end)
    phase_id = clip_phase_id(corpus, video_id, start, end)
    phase = vocabulary.phases[phase_id]
    other_ids = [other_id for other_id in corpus.video_ids if other_id != video_id]
    group_ids = [other_id for other_id in other_ids if corpus.phase_seconds_by_video[other_id][phase_id] > 0]
    if not group_ids:
        raise ValueError(
            f"no other procedure has a {phase} {dataset.phase_word}, so this clip has nothing to be compared with"
        )

    actions = [
        action_evidence(corpus, other_ids, action, length) for action in clip_actions(corpus, video_id, start, end)
    ]
    main_actions = [action for action in actions if action["main"]]
    least_shared = min(
        main_actions,
        key=lambda action: share_among(action["others_with_it_in_this_phase"], action["others_with_this_phase"]),
    )
    hardest_to_match = min(
        main_actions, key=lambda action: share_among(action["others_with_as_much"], action["others_with_this_phase"])
    )
    least_shared_share = share_among(
        least_shared["others_with_it_in_this_phase"], least_shared["others_with_this_phase"]
    )
    hardest_to_match_share = share_among(
        hardest_to_match["others_with_as_much"], hardest_to_match["others_with_this_phase"]
    )
    definitions = [
        CLIP_ACTIONS.judged(
            dataset,
            verdict_for_share(least_shared_share),
            least_shared_main_action=least_shared["action"],
            others_with_it_in_this_phase=least_shared["others_with_it_in_this_phase"],
            others_compared=least_shared["others_with_this_phase"],
        ),
        CLIP_AMOUNT.judged(
            dataset,
            verdict_for_share(hardest_to_match_share),
            hardest_to_match_main_action=hardest_to_match["action"],
            seconds=hardest_to_match["seconds"],
            others_with_as_much=hardest_to_match["others_with_as_much"],
            others_compared=hardest_to_match["others_with_this_phase"],
        ),
    ]

    not_judged = []
    pattern = pattern_evidence(index, clip_description, phase_id, other_ids, length)
    if pattern is None:
        not_judged.append(
            {"name": CLIP_PATTERN.name, "why": f"no other procedure has a {length}-second stretch of {phase}"}
        )
    else:
        definitions.append(
            CLIP_PATTERN.judged(
                dataset,
                verdict_for_share(pattern["others_with_close_match"] / len(group_ids)),
                others_with_close_match=pattern["others_with_close_match"],
                an_ordinary_stretch_of_this_phase_has_one_in=pattern["an_ordinary_stretch_of_this_phase_has_one_in"],
                others_compared=len(group_ids),
            )
        )

    clip_seconds = corpus.presence_by_video[video_id][start:end].sum(axis=0)
    usual_shares = np.mean(
        [
            corpus.activity_seconds_by_video[other_id][phase_id] / corpus.phase_seconds_by_video[other_id][phase_id]
            for other_id in group_ids
        ],
        axis=0,
    )
    performing = others_performing(corpus, group_ids, phase_id)
    usual_ids = [
        int(action_id)
        for action_id in np.argsort(-usual_shares, kind="stable")[:MAX_USUAL_ACTIONS]
        if usual_shares[action_id] >= NOTABLE_SHARE_DIFFERENCE
    ]
    return {
        "scope": "clip",
        "video_id": video_id,
        "start": start,
        "end": end,
        "phase": phase,
        "compared_with": f"the {phase} {dataset.phase_word} of the {len(group_ids)} other procedures that have one",
        "others_with_this_phase": len(group_ids),
        "definitions": definitions,
        **({"not_judged": not_judged} if not_judged else {}),
        "actions_in_clip": actions,
        "others_mostly_do_in_this_phase": [
            {
                "action": vocabulary.actions[action_id],
                "share_of_their_phase": round(float(usual_shares[action_id]), 2),
                "others_with_it_in_this_phase": int(performing[action_id]),
                "seconds_in_clip": int(clip_seconds[action_id]),
            }
            for action_id in usual_ids
        ],
        "close_matches": pattern["close_matches"] if pattern else [],
    }


def phase_shares(corpus: Corpus, phase_id: int) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """Describe one phase in every procedure that has it.

    Args:
        corpus: The annotated procedures.
        phase_id: Phase to describe.

    Returns:
        The phase duration in each procedure that contains the phase, and the
        share of the phase during which every action is active in each.
    """
    seconds_by_video = {
        video_id: int(corpus.phase_seconds_by_video[video_id][phase_id])
        for video_id in corpus.video_ids
        if corpus.phase_seconds_by_video[video_id][phase_id] > 0
    }
    shares_by_video = {
        video_id: corpus.activity_seconds_by_video[video_id][phase_id] / seconds
        for video_id, seconds in seconds_by_video.items()
    }
    return seconds_by_video, shares_by_video


def notable_actions(
    corpus: Corpus,
    seconds: np.ndarray,
    observed: np.ndarray,
    other_shares: np.ndarray,
    performing: np.ndarray,
    main_ids: Iterable[int] = (),
) -> list[dict]:
    """Pick the actions that say most about how a phase or procedure differs from the others.

    These are its main actions, the actions whose share of time is furthest
    from the others' median, and the actions few others perform.

    Args:
        corpus: The annotated procedures.
        seconds: Seconds each action is active in the judged material.
        observed: Share of the judged material during which each action is active.
        other_shares: The same shares in the other procedures, shape ``(procedures, actions)``.
        performing: Number of other procedures performing each action.
        main_ids: Ids of the main actions of the judged material.

    Returns:
        One record per action with its seconds and share of time here, the
        others' median share, how many of them give it a larger share, and
        how many perform it at all, longest first.
    """
    group_size = len(other_shares)
    usual = np.median(other_shares, axis=0)
    difference = np.abs(observed - usual)
    is_used = seconds >= MIN_ACTION_SECONDS
    differing_ids = np.flatnonzero(is_used & (difference >= NOTABLE_SHARE_DIFFERENCE))
    differing_ids = differing_ids[np.argsort(-difference[differing_ids], kind="stable")][:MAX_REPORTED_DIFFERENCES]
    uncommon_ids = np.flatnonzero(is_used & (performing < SOMEWHAT_UNUSUAL_SHARE * group_size))
    uncommon_ids = uncommon_ids[np.argsort(-seconds[uncommon_ids], kind="stable")][:MAX_UNCOMMON_ACTIONS]

    main_ids = [int(action_id) for action_id in main_ids]
    notable_ids = dict.fromkeys([*main_ids, *differing_ids.tolist(), *uncommon_ids.tolist()])
    return [
        {
            "action": corpus.vocabulary.actions[action_id],
            "seconds": int(seconds[action_id]),
            "share_here": round(float(observed[action_id]), 2),
            "main": action_id in main_ids,
            "median_share_in_others": round(float(usual[action_id]), 2),
            "others_with_larger_share": int((other_shares[:, action_id] > observed[action_id]).sum()),
            "others_with_it": int(performing[action_id]),
        }
        for action_id in sorted(notable_ids, key=lambda action_id: -seconds[action_id])
    ]


def absent_actions(corpus: Corpus, seconds: np.ndarray, other_shares: np.ndarray, performing: np.ndarray) -> list[dict]:
    """List the actions most other procedures perform that the judged material lacks.

    Args:
        corpus: The annotated procedures.
        seconds: Seconds each action is active in the judged material.
        other_shares: Share of time per action in the other procedures, shape ``(procedures, actions)``.
        performing: Number of other procedures performing each action.

    Returns:
        The absent actions the others spend most time on, with the others'
        median share of time and the number of them performing each.
    """
    usual = np.median(other_shares, axis=0)
    absent_ids = np.flatnonzero((seconds == 0) & (performing >= COMMON_SHARE * len(other_shares)))
    absent_ids = absent_ids[np.argsort(-usual[absent_ids], kind="stable")][:MAX_ABSENT_ACTIONS]
    return [
        {
            "action": corpus.vocabulary.actions[action_id],
            "median_share_in_others": round(float(usual[action_id]), 2),
            "others_with_it": int(performing[action_id]),
        }
        for action_id in absent_ids
    ]


def phase_typicality(index: SimilarityIndex, video_id: str, phase: str) -> dict:
    """Judge whether one phase of a procedure was carried out in a typical way.

    The phase is compared with the same phase of the other procedures by three
    definitions: whether its main actions are performed there, how its time is
    divided among actions, and how long it took.

    Args:
        index: The similarity index.
        video_id: Procedure id.
        phase: Phase name.

    Returns:
        A report with where the phase lies, the size of the comparison group,
        one entry per definition, the actions that set the phase apart, and
        the common actions it lacks. Counts of other procedures refer to this
        phase only.

    Raises:
        UnknownNameError: If the procedure or phase does not exist.
        ValueError: If the phase is the label for seconds outside the operation, the procedure
            does not contain the phase, or no other procedure does.
    """
    corpus = index.corpus
    vocabulary, dataset = corpus.vocabulary, corpus.dataset
    corpus.require_video(video_id)
    phase_id = corpus.require_operative_phase(phase)
    seconds_by_video, shares_by_video = phase_shares(corpus, phase_id)
    if video_id not in seconds_by_video:
        raise ValueError(f"{video_id} has no {phase} {dataset.phase_word}")

    group_ids = [other_id for other_id in seconds_by_video if other_id != video_id]
    compared = len(group_ids)
    if not compared:
        raise ValueError(
            f"no other procedure has a {phase} {dataset.phase_word}, so that of {video_id} has nothing to be "
            "compared with"
        )
    observed = shares_by_video[video_id]
    other_shares = np.array([shares_by_video[other_id] for other_id in group_ids])
    seconds = corpus.activity_seconds_by_video[video_id][phase_id]
    performing = others_performing(corpus, group_ids, phase_id)

    main_ids = np.flatnonzero((observed > 0) & (observed >= min(MAIN_ACTION_SHARE, observed.max())))
    least_shared_id = int(main_ids[performing[main_ids].argmin()]) if len(main_ids) else None

    weights = index.feature_weights[: len(vocabulary.action_components)]
    likeness_by_video = mean_likeness({other_id: shares * weights for other_id, shares in shares_by_video.items()})
    mix_verdict, less_alike = likeness_judgement(likeness_by_video, video_id)

    span_df = corpus.phase_span_df
    span_df = span_df[(span_df["video_id"] == video_id) & (span_df["phase"] == phase)]
    other_durations = np.array([seconds_by_video[other_id] for other_id in group_ids])
    definitions = [
        PHASE_ACTIONS.judged(
            dataset,
            strictest(verdict_for_share(performing[action_id] / compared) for action_id in main_ids),
            least_shared_main_action=None if least_shared_id is None else vocabulary.actions[least_shared_id],
            others_with_it_in_this_phase=None if least_shared_id is None else int(performing[least_shared_id]),
            others_compared=compared,
        ),
        PHASE_MIX.judged(dataset, mix_verdict, others_less_like_the_rest=less_alike, others_compared=compared),
        PHASE_DURATION.judged(dataset, **duration_judgement(seconds_by_video[video_id], other_durations)),
    ]
    return {
        "scope": "phase",
        "video_id": video_id,
        "phase": phase,
        "spans": [{"start": int(span.start), "end": int(span.end)} for span in span_df.itertuples()],
        "compared_with": f"the {phase} {dataset.phase_word} of the {compared} other procedures that have one",
        "others_with_this_phase": compared,
        "definitions": definitions,
        "actions_in_phase": notable_actions(corpus, seconds, observed, other_shares, performing, main_ids),
        "common_actions_absent_here": absent_actions(corpus, seconds, other_shares, performing),
    }


def video_typicality(index: SimilarityIndex, video_id: str) -> dict:
    """Judge whether a whole procedure was typical.

    The procedure is compared with all others by its duration, by the order
    of its phases where procedures go through them one after another, by how
    its time is divided among the phases, and by how it is divided among
    actions. Every phase is also judged on its own.

    Args:
        index: The similarity index.
        video_id: Procedure id.

    Returns:
        A report with the size of the comparison group, one entry per
        definition, a row per phase, and the actions that set the procedure
        apart. The phases the procedure lacks are listed with the order of its
        phases where that is judged, and by themselves where it is not. A
        phase no other procedure has gets a row without verdicts.

    Raises:
        UnknownNameError: If the procedure does not exist.
    """
    corpus = index.corpus
    vocabulary, dataset = corpus.vocabulary, corpus.dataset
    corpus.require_video(video_id)
    other_ids = [other_id for other_id in corpus.video_ids if other_id != video_id]
    compared = len(other_ids)

    order_by_video = {
        candidate_id: tuple(span_df["phase"]) for candidate_id, span_df in corpus.phase_span_df.groupby("video_id")
    }
    phase_order = order_by_video[video_id]
    same_order = sum(order_by_video[other_id] == phase_order for other_id in other_ids)
    absent_phases = [
        {"phase": phase, "others_without_it": sum(phase not in order_by_video[other_id] for other_id in other_ids)}
        for phase in corpus.operative_phases
        if phase not in phase_order
    ]

    phase_rows = []
    for phase in dict.fromkeys(phase_order):
        phase_id = vocabulary.phase_id(phase)
        if not any(corpus.phase_seconds_by_video[other_id][phase_id] for other_id in other_ids):
            seconds = int(corpus.phase_seconds_by_video[video_id][phase_id])
            phase_rows.append({"phase": phase, "seconds": seconds, "others_with_this_phase": 0})
            continue
        report = phase_typicality(index, video_id, phase)
        judged_by_name = {definition["name"]: definition for definition in report["definitions"]}
        duration = judged_by_name["duration"]
        phase_rows.append(
            {
                "phase": phase,
                "seconds": duration["seconds"],
                "median_seconds_in_others": duration["median_seconds_in_others"],
                "others_shorter": duration["others_shorter"],
                "others_longer": duration["others_longer"],
                "others_with_this_phase": report["others_with_this_phase"],
                "duration": duration["verdict"],
                "actions": judged_by_name["actions"]["verdict"],
                "mix": judged_by_name["mix"]["verdict"],
            }
        )

    operative_ids = [vocabulary.phase_id(phase) for phase in corpus.operative_phases]
    phase_likeness = mean_likeness(
        {
            candidate_id: corpus.phase_seconds_by_video[candidate_id][operative_ids]
            / corpus.duration_by_video[candidate_id]
            for candidate_id in corpus.video_ids
        }
    )
    phases_verdict, phases_less_alike = likeness_judgement(phase_likeness, video_id)

    weights = index.feature_weights[: len(vocabulary.action_components)]
    seconds_by_video = {
        candidate_id: corpus.activity_seconds_by_video[candidate_id].sum(axis=0) for candidate_id in corpus.video_ids
    }
    shares_by_video = {
        candidate_id: seconds / corpus.duration_by_video[candidate_id]
        for candidate_id, seconds in seconds_by_video.items()
    }
    mix_likeness = mean_likeness({candidate_id: shares * weights for candidate_id, shares in shares_by_video.items()})
    mix_verdict, mix_less_alike = likeness_judgement(mix_likeness, video_id)

    other_shares = np.array([shares_by_video[other_id] for other_id in other_ids])
    performing = others_performing(corpus, other_ids)
    durations = np.array([corpus.duration_by_video[other_id] for other_id in other_ids])
    definitions = [VIDEO_DURATION.judged(dataset, **duration_judgement(corpus.duration_by_video[video_id], durations))]
    if dataset.phases_in_sequence:
        definitions.append(
            VIDEO_ORDER.judged(
                dataset,
                verdict_for_share(same_order / compared),
                phase_order=list(phase_order),
                others_with_same_order=int(same_order),
                others_compared=compared,
                absent_phases=absent_phases,
            )
        )
    definitions += [
        VIDEO_PHASES.judged(
            dataset, phases_verdict, others_less_like_the_rest=phases_less_alike, others_compared=compared
        ),
        VIDEO_MIX.judged(dataset, mix_verdict, others_less_like_the_rest=mix_less_alike, others_compared=compared),
    ]
    return {
        "scope": "procedure",
        "video_id": video_id,
        "compared_with": f"the {compared} other procedures",
        "others": compared,
        "definitions": definitions,
        **({} if dataset.phases_in_sequence else {"absent_phases": absent_phases}),
        "phases": phase_rows,
        "actions_in_procedure": notable_actions(
            corpus, seconds_by_video[video_id], shares_by_video[video_id], other_shares, performing
        ),
    }
