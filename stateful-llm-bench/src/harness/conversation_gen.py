"""Deterministic synthetic multi-turn conversations for a robot assistant.

Conversations are built from coherent, topic-specific robot dialogue rather than random
word soup, while preserving the same turn-length distribution for reproducible benchmarks.
Assistant turns are SCRIPTED (teacher-forced into history) so that stateless and stateful
runs see byte-identical prompts; the model's own generations are timed but discarded.
"""
from __future__ import annotations
import json
import random
from pathlib import Path

import numpy as np

TOPICS: dict[str, dict[str, list[str]]] = {
    "robot navigation": {
        "things": ["the corridor map", "the forward lidar scan", "the next waypoint",
                   "the docking bay", "the obstacle map", "the local path", "the east doorway",
                   "the stairwell landing", "the charging station route", "the crosswalk zone"],
        "states": ["is clear for the next few metres", "shows a cart parked near the wall",
                   "lines up with the saved floor plan", "has one blocked lane on the right",
                   "is drift-free after the latest update", "still matches the previous route"],
        "actions": ["I will keep the current heading and re-check at the next marker",
                    "I will slow down and re-scan before moving forward",
                    "I will route around it through the open side aisle",
                    "I will hold position until the lane is clear",
                    "I will save this check point to the session log"],
        "notes": ["The floor surface is dry and well lit.",
                  "The corridor is narrow, so I am keeping extra clearance.",
                  "The map offset is within two centimetres.",
                  "A pedestrian crossed earlier, so I am watching the junction.",
                  "The lift lobby is busier than expected today."],
        "user_short": ["Check {thing}.", "Verify {thing}.", "Status of {thing}?"],
        "user_long": ["Please check {thing} and tell me whether it is still safe to continue.",
                      "I want to move ahead, so verify {thing} and report any change you notice.",
                      "Before the next move, review {thing} and explain what you plan to do.",
                      "Give me a quick update on {thing}, including anything that could block the route."],
    },
    "battery status": {
        "things": ["the battery pack", "the state of charge", "the cell balance",
                   "the charge controller", "the discharge counter", "the thermal sensor",
                   "the power rail", "the backup cell", "the charging dock", "the voltage reading"],
        "states": ["is holding steady near seventy percent", "shows a small imbalance on cell four",
                   "is within the normal temperature range", "dropped slightly during the last move",
                   "is charging at the expected rate", "has plenty of reserve for the next task"],
        "actions": ["I will keep monitoring it and report if it falls below the threshold",
                    "I will reduce motor current until the cells balance again",
                    "I will continue the task and schedule a top-up at the dock",
                    "I will log the reading in the power session history",
                    "I will run a short diagnostic before the next cycle"],
        "notes": ["The pack has completed about forty charge cycles.",
                  "Power draw is normal for this stage of the task.",
                  "The dock connector is seated firmly.",
                  "Cell temperature is stable near thirty degrees.",
                  "No unexpected voltage sag was observed."],
        "user_short": ["Check {thing}.", "Battery status?", "Read {thing}."],
        "user_long": ["Please check {thing} and tell me how much runtime we still have.",
                      "We are about to start a longer task, so check {thing} and report the margin.",
                      "Give me an update on {thing} and say whether we need to recharge first.",
                      "Monitor {thing} and explain what you will do if the level keeps dropping."],
    },
    "task planning": {
        "things": ["the current task list", "the next subtask", "the dependency chain",
                   "the shift schedule", "the handover checklist", "the priority queue",
                   "the delivery deadline", "the resource plan", "the step counter", "the goal list"],
        "states": ["has three items ready to run", "puts the inspection step ahead of packing",
                   "is waiting on the charging task to finish", "fits inside the remaining shift time",
                   "has one blocked dependency that needs attention", "is consistent with yesterday’s plan"],
        "actions": ["I will start the highest-priority item next and keep the rest queued",
                    "I will move the blocked step to the end of the list",
                    "I will reserve a short buffer before the deadline",
                    "I will ask for confirmation before changing the order",
                    "I will update the session log once the step completes"],
        "notes": ["The plan leaves about ten minutes of slack.",
                  "No task is overdue at the moment.",
                  "The next handover is due at the end of the hour.",
                  "The robot has enough charge for the queued work.",
                  "All required tools are already on the cart."],
        "user_short": ["Review {thing}.", "Plan status?", "Check {thing}."],
        "user_long": ["Please review {thing} and tell me what we should do next.",
                      "We have limited time, so check {thing} and suggest the best order of work.",
                      "Before we continue, look at {thing} and flag anything that is blocked.",
                      "Explain how {thing} looks after the last completed step."],
    },
    "object recognition": {
        "things": ["the camera frame", "the bounding box list", "the label confidence",
                   "the object detector", "the occlusion check", "the shelf image",
                   "the package label", "the foreground mask", "the depth overlay", "the object tracker"],
        "states": ["shows a cereal box with high confidence", "found a partially hidden cup on the left",
                   "clears the target object near the centre", "reports low confidence on the shiny wrapper",
                   "matches the previous frame with only a small shift", "contains two objects that overlap closely"],
        "actions": ["I will move the camera slightly closer and run the detector again",
                    "I will keep the existing label and lower the confidence threshold",
                    "I will ignore the occluded item until it is fully visible",
                    "I will record the recognised class in the session log",
                    "I will ask the arm to wait while I verify the label"],
        "notes": ["Lighting in this part of the room is uneven.",
                  "The object is close enough for a clear view.",
                  "The camera exposure has already been adjusted.",
                  "The last capture was sharp and not blurred.",
                  "The tracker has kept the same identity for several frames."],
        "user_short": ["Check {thing}.", "What does {thing} show?", "Inspect {thing}."],
        "user_long": ["Please inspect {thing} and tell me whether the target object is visible.",
                      "I need a reliable answer, so check {thing} and explain your confidence.",
                      "Look at {thing} and report what you recognise before the arm moves.",
                      "Verify {thing} again and tell me if anything is partially hidden."],
    },
    "manipulation": {
        "things": ["the gripper", "the grasp pose", "the payload estimate", "the wrist joint",
                   "the lift motor", "the finger contact sensor", "the object handle",
                   "the tray position", "the arm clearance", "the force reading"],
        "states": ["is aligned with the centre of the handle", "reports firm contact on both fingers",
                   "shows a light payload that is safe to lift", "is slightly off the planned grasp axis",
                   "is clear of the shelf edge", "has enough torque margin for the lift"],
        "actions": ["I will close the gripper slowly and check for slip before lifting",
                    "I will adjust the wrist by a few degrees and retry the grasp",
                    "I will lift only a few centimetres first to verify contact",
                    "I will place the object back on the tray if the load shifts",
                    "I will record the payload weight in the session log"],
        "notes": ["The arm has plenty of workspace in front of it.",
                  "The object surface is smooth but not slippery.",
                  "The tray is stable and within reach.",
                  "The last grasp completed without any slip.",
                  "Nothing else is inside the gripper’s safety zone."],
        "user_short": ["Check {thing}.", "Grasp status?", "Inspect {thing}."],
        "user_long": ["Please check {thing} and tell me whether it is safe to lift the object.",
                      "Before closing the gripper, inspect {thing} and describe the alignment.",
                      "I want a steady pick, so verify {thing} and explain your next adjustment.",
                      "Give me an update on {thing} and flag any sign of slip."],
    },
    "sensor calibration": {
        "things": ["the IMU bias", "the camera extrinsics", "the wheel odometry", "the depth offset",
                   "the lidar reference target", "the joint encoder zero", "the force sensor tare",
                   "the gyro drift estimate", "the time synchronisation", "the calibration table"],
        "states": ["is within the expected tolerance", "shows a small drift on the pitch axis",
                   "matches the reference target closely", "needs a fresh offset before the next run",
                   "is stable after the warm-up period", "reads slightly low compared with the standard"],
        "actions": ["I will keep the current calibration and re-check it after the warm-up",
                    "I will apply the measured offset and verify it once more",
                    "I will re-run the calibration routine at the next stop",
                    "I will log the residual error for the maintenance record",
                    "I will ignore the outlier and take a second reading"],
        "notes": ["The reference target is fixed on the bench.",
                  "Temperature has not changed much since the last check.",
                  "The calibration routine completed without a timeout.",
                  "The residual error is smaller than the tolerance in the manual.",
                  "No vibration was detected during the measurement."],
        "user_short": ["Check {thing}.", "Calibration status?", "Verify {thing}."],
        "user_long": ["Please verify {thing} and tell me whether the residual error is acceptable.",
                      "We changed a sensor mount, so check {thing} and report the current offset.",
                      "Before the next task, review {thing} and explain what correction you would make.",
                      "Give me an update on {thing} and say whether we need to recalibrate."],
    },
    "human instruction": {
        "things": ["the latest request", "the clarification note", "the user preference",
                   "the confirmation phrase", "the instruction log", "the safety rule",
                   "the current command", "the handover message", "the task description", "the priority note"],
        "states": ["is clear enough to act on immediately", "needs one detail before I can start",
                   "matches a preference you gave earlier", "has been recorded in the session log",
                   "conflicts slightly with the previous instruction", "is ready for confirmation"],
        "actions": ["I will carry out the request and report back when it is done",
                    "I will ask a short follow-up question before moving",
                    "I will follow your latest instruction over the older one",
                    "I will read the request back to confirm I understood it",
                    "I will keep the task on hold until you approve"],
        "notes": ["I have kept the wording from your message in the session record.",
                  "Nothing in the request conflicts with the safety rules.",
                  "The request fits into the current task queue.",
                  "I can complete this without interrupting the main task.",
                  "You can change the instruction at any point before I begin."],
        "user_short": ["Check {thing}.", "Did you get {thing}?", "Confirm {thing}."],
        "user_long": ["Please confirm {thing} and tell me how you plan to carry it out.",
                      "I want to make sure we agree, so review {thing} and repeat it back to me.",
                      "Before you act, check {thing} and ask for anything that is still missing.",
                      "Review {thing} and tell me whether it changes the current plan."],
    },
    "error recovery": {
        "things": ["the fault code", "the retry counter", "the watchdog timer", "the fallback plan",
                   "the safe state check", "the error log", "the motor controller",
                   "the network link", "the recovery script", "the emergency stop circuit"],
        "states": ["is clear after one retry", "points to a temporary sensor timeout",
                   "has triggered twice during the last minute", "has returned to the normal range",
                   "is still waiting for the service to answer", "shows no hardware damage"],
        "actions": ["I will retry the action once and then fall back to the safe state",
                    "I will pause for a few seconds and re-check the connection",
                    "I will log the fault and continue with the backup routine",
                    "I will stop the current motion until the error clears",
                    "I will run the recovery script and verify the result"],
        "notes": ["The safety stop engaged as expected.",
                  "No person was near the arm when the fault occurred.",
                  "The error cleared without a power cycle.",
                  "The backup routine is available and ready.",
                  "I will keep watching the log for a repeat of the fault."],
        "user_short": ["Check {thing}.", "Any error?", "Review {thing}."],
        "user_long": ["Please review {thing} and tell me whether it is safe to resume the task.",
                      "We just saw a warning, so check {thing} and explain what happened.",
                      "Before restarting, inspect {thing} and say which recovery step you will use.",
                      "Give me an update on {thing} and flag any risk of the fault returning."],
    },
    "path replanning": {
        "things": ["the blocked route", "the cost map", "the detour candidate", "the local planner",
                   "the replan request", "the narrow passage", "the alternate corridor",
                   "the dynamic obstacle", "the goal approach", "the route queue"],
        "states": ["is open again after the obstacle moved", "adds about twenty seconds to the trip",
                   "still shows the north passage as blocked", "looks shorter than the original path",
                   "needs one more scan before the planner commits", "keeps the robot inside the safe zone"],
        "actions": ["I will switch to the alternate corridor and keep the same goal",
                    "I will wait briefly to see whether the obstacle clears",
                    "I will ask the local planner for a fresh route",
                    "I will keep the old route as a fallback in the session log",
                    "I will slow down while passing the narrow section"],
        "notes": ["The new route avoids the crowded junction.",
                  "The detour stays within the mapped area.",
                  "The planner found a solution in under a second.",
                  "There is enough battery for the longer path.",
                  "The robot will pass the doorway with room to spare."],
        "user_short": ["Check {thing}.", "Replan status?", "Review {thing}."],
        "user_long": ["Please check {thing} and tell me which route you recommend now.",
                      "The old path is blocked, so review {thing} and explain the new plan.",
                      "Before moving, inspect {thing} and tell me how much time the detour adds.",
                      "Give me an update on {thing} and say whether the alternate route is safe."],
    },
    "memory recall": {
        "things": ["the earlier task", "the saved location", "the known object",
                   "the previous request", "the session log", "the last confirmed goal",
                   "the remembered preference", "the earlier waypoint", "the stored label",
                   "the previous handover note"],
        "states": ["was completed just before this turn", "is still saved from earlier in the session",
                   "matches what we agreed on a few turns ago", "has not changed since it was recorded",
                   "was updated after the last confirmation", "needs a quick check before we rely on it"],
        "actions": ["I will use the saved value and confirm it before acting",
                    "I will keep the earlier request in mind for the rest of the session",
                    "I will refer back to the session log if anything looks unfamiliar",
                    "I will update the entry once this step is finished",
                    "I will ask you to confirm if the remembered detail seems out of date"],
        "notes": ["The session log still has the full record from earlier.",
                  "I can see the previous value and the time it was stored.",
                  "Nothing has overwritten that entry since the last turn.",
                  "The record matches the detail you gave me before.",
                  "I will keep the same label for the rest of this conversation."],
        "user_short": ["Recall {thing}.", "Check {thing}.", "What about {thing}?"],
        "user_long": ["Please recall {thing} and tell me what we decided earlier in the session.",
                      "I want to check your memory, so review {thing} and repeat the key detail.",
                      "Before we move on, look at {thing} and confirm it is still accurate.",
                      "Give me an update on {thing} and say whether anything has changed since then."],
    },
}

FILLER_CONNECTORS = ["Please also note that", "For context,", "As a reminder,", "After that,",
                     "Before continuing,", "One more detail:"]
LENGTHS = [5, 10, 20, 40, 80]
WORDS_PER_TOKEN = 0.75


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _compose(rng: random.Random, topic: str, template: str, thing: str, state: str,
             action: str, extras: list[str], target_words: int, who: str) -> str:
    bank = TOPICS[topic]
    base = template.format(thing=thing)
    if who == "assistant":
        if target_words <= 12:
            base = _cap(f"{thing} {state}.")
        elif rng.random() < 0.5:
            base = _cap(f"{thing} {state}. {action}.")
        else:
            base = _cap(f"I checked {thing}: it {state}. {action}.")
    parts = [base.strip()]
    pool = list(extras)
    rng.shuffle(pool)
    for clause in pool:
        candidate = " ".join(parts)
        if len(candidate.split()) >= target_words * 0.9:
            break
        if who == "assistant":
            parts.append(_cap(clause))
        else:
            conn = rng.choice(FILLER_CONNECTORS)
            parts.append(f"{conn} {clause[:1].lower() + clause[1:]}")
    text = " ".join(parts)
    words = text.split()
    limit = max(6, round(target_words * 1.45))
    if len(words) > limit:
        # Prefer keeping complete sentences; never stop mid-sentence.
        kept = []
        for sentence in text.split(". "):
            sentence = sentence.strip()
            if not sentence:
                continue
            cand = " ".join(kept + [sentence])
            if len(cand.split()) + (1 if kept else 0) > limit and kept:
                break
            kept.append(sentence)
        text = ". ".join(kept)
        if not text.endswith("."):
            text += "."
    return text


def _extras(rng: random.Random, bank: dict[str, list[str]]) -> list[str]:
    pool = list(bank["notes"])
    rng.shuffle(pool)
    return pool


def generate(lengths=LENGTHS, per_length: int = 30, seed: int = 42) -> list[dict]:
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    convos, cid = [], 0
    topic_names = list(TOPICS)
    for n_turns in lengths:
        for _ in range(per_length):
            cid += 1
            topic = topic_names[(cid - 1) % len(topic_names)] if seed == 42 else rng.choice(topic_names)
            bank = TOPICS[topic]
            turns = []
            recent: list[tuple[str, str]] = []
            for t_idx in range(n_turns):
                u = max(4, int(nrng.gamma(3.0, 6.0)))
                a = max(8, int(nrng.gamma(4.0, 12.0)))
                thing = rng.choice(bank["things"])
                if recent and rng.random() < 0.18:
                    thing = recent[-1][0] if rng.random() < 0.5 else rng.choice(bank["things"])
                state = rng.choice(bank["states"])
                action = rng.choice(bank["actions"])
                user_tpl = rng.choice(bank["user_short"] if u < 10 else bank["user_long"])
                if t_idx > 0 and rng.random() < 0.12:
                    prev_thing, _ = recent[-1]
                    user_tpl = rng.choice([
                        "Earlier you checked {thing}; now check {thing2}.",
                        "Following up on {thing2}, compare it with what you stored for {thing}.",
                    ]).format(thing=prev_thing, thing2=thing).replace("{thing2}", thing)
                    # Templates above already contain {thing2}; ensure safe formatting.
                user_text = _compose(rng, topic, user_tpl, thing, state, action,
                                     _extras(rng, bank), max(3, round(u * WORDS_PER_TOKEN)), "user")
                asst_tpl = rng.choice(["", "", "reply"])
                assistant_text = _compose(rng, topic, asst_tpl, thing, state, action,
                                          _extras(rng, bank), max(4, round(a * WORDS_PER_TOKEN)),
                                          "assistant")
                if t_idx > 0 and rng.random() < 0.15:
                    prev_thing, _ = recent[-1]
                    assistant_text = (_cap(f"From the session log, I still have the record for {prev_thing}. ")
                                      + assistant_text)
                turns.append({"user": user_text, "assistant": assistant_text,
                              "user_tokens_target": u, "assistant_tokens_target": a})
                recent.append((thing, assistant_text))
            convos.append({"conversation_id": cid, "topic": topic, "target_length": n_turns, "turns": turns})
    return convos


def save(convos: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for c in convos:
            f.write(json.dumps(c) + "\n")


def load(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f]
