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
    "warehouse picking": {
        "things": ["the pick list", "the shelf location", "the bin label", "the target tote",
                   "the item barcode", "the pick sequence", "the aisle map", "the tote weight",
                   "the next order line", "the packing station"],
        "states": ["matches the stock record and is ready to pick", "is on the second shelf behind two other totes",
                   "shows one item short of the requested quantity", "is assigned to the nearest open tote",
                   "has a barcode that scans cleanly", "needs a second scan before it can be packed"],
        "actions": ["I will pick the item and scan it into the target tote",
                    "I will re-check the shelf label before removing anything",
                    "I will flag the shortage and continue with the next order line",
                    "I will move to the packing station once the tote is complete",
                    "I will record the pick count in the session log"],
        "notes": ["The aisle is clear and the floor markings are visible.",
                  "The tote is empty and seated correctly on the cart.",
                  "The barcode scanner returned a clean read.",
                  "Nothing fragile is on top of the item.",
                  "The next order line is in the same aisle."],
        "user_short": ["Check {thing}.", "Pick status?", "Scan {thing}."],
        "user_long": ["Please check {thing} and tell me whether it matches the order.",
                      "Before picking, review {thing} and report any discrepancy.",
                      "Give me an update on {thing} and explain what you will do next.",
                      "Inspect {thing} and say whether the tote is ready to move."],
    },
    "inventory audit": {
        "things": ["the cycle count", "the stock level", "the shelf tag", "the expected quantity",
                   "the count variance", "the batch number", "the audit sheet", "the cold storage crate",
                   "the backroom shelf", "the replenishment list"],
        "states": ["matches the expected quantity exactly", "is short by two units after the morning count",
                   "has one batch that is close to its expiry date", "needs a recount on the lower shelf",
                   "is ready for supervisor sign-off", "shows a tag that does not match the system record"],
        "actions": ["I will recount the shelf and update the audit sheet",
                    "I will flag the variance and take a second reading",
                    "I will move the older batch to the front of the shelf",
                    "I will record the batch number before closing the count",
                    "I will request a replenishment for the short item"],
        "notes": ["The audit sheet has enough blank rows for the recount.",
                  "The shelf is well lit and the labels are readable.",
                  "No stock moved during the count.",
                  "The cold storage door stayed closed throughout.",
                  "The supervisor will review the sheet at the end of the shift."],
        "user_short": ["Audit {thing}.", "Check {thing}.", "Count status?"],
        "user_long": ["Please audit {thing} and tell me whether the count is accurate.",
                      "We are closing the shift, so review {thing} and report any variance.",
                      "Check {thing} and explain what correction you would record.",
                      "Give me an update on {thing} and say whether it needs a recount."],
    },
    "quality inspection": {
        "things": ["the inspection sample", "the surface finish", "the weld seam", "the label alignment",
                   "the scratch check", "the packaging seal", "the thickness reading", "the reject bin",
                   "the quality checklist", "the barcode print"],
        "states": ["passes the visual check with no visible defects", "shows a small scratch near the corner",
                   "has a seal that looks slightly uneven", "matches the reference sample within tolerance",
                   "needs a closer look under the inspection light", "fails the thickness limit by a small margin"],
        "actions": ["I will mark the sample as passing and move it to the next station",
                    "I will hold the item and inspect it under the bright light",
                    "I will place the defective part in the reject bin",
                    "I will re-measure the thickness before recording the result",
                    "I will note the finding on the quality checklist"],
        "notes": ["The inspection light is on and the lens is clean.",
                  "The reference sample is sitting beside the station.",
                  "The reject bin has been emptied this shift.",
                  "The checklist has a field for the measured value.",
                  "The next sample is already waiting on the tray."],
        "user_short": ["Inspect {thing}.", "Quality status?", "Check {thing}."],
        "user_long": ["Please inspect {thing} and tell me whether it passes the quality check.",
                      "Before packing, review {thing} and report any visible defect.",
                      "Check {thing} against the reference and explain your decision.",
                      "Give me an update on {thing} and say whether it should be rejected."],
    },
    "delivery handoff": {
        "things": ["the delivery docket", "the parcel label", "the recipient list", "the loading bay",
                   "the handover window", "the signature pad", "the route sheet", "the secure tote",
                   "the receiving door", "the proof-of-delivery photo"],
        "states": ["is ready for the courier to collect", "shows the parcel label matches the docket",
                   "is waiting for a signature at the front desk", "has one parcel that was left off the cart",
                   "is confirmed by the recipient", "needs a photo before the handover is closed"],
        "actions": ["I will scan the docket and hand the parcel to the courier",
                    "I will take a proof-of-delivery photo before leaving",
                    "I will ask the recipient to confirm the package count",
                    "I will return the unsigned item to the secure tote",
                    "I will update the handover status in the session log"],
        "notes": ["The loading bay is clear for the next vehicle.",
                  "The recipient is expected at the front desk in a few minutes.",
                  "The secure tote is locked and attached to the cart.",
                  "The signature pad is charged and connected.",
                  "Nothing else is due at this stop."],
        "user_short": ["Check {thing}.", "Handover status?", "Confirm {thing}."],
        "user_long": ["Please check {thing} and tell me whether the handover can proceed.",
                      "The courier is waiting, so review {thing} and confirm it is ready.",
                      "Before leaving, inspect {thing} and explain what still needs to be done.",
                      "Give me an update on {thing} and say whether the recipient has confirmed."],
    },
    "charging dock": {
        "things": ["the charging dock", "the contact pins", "the charge cable", "the dock indicator",
                   "the connector latch", "the charging schedule", "the dock lock", "the power supply",
                   "the battery coolant line", "the dock alignment camera"],
        "states": ["is aligned and ready to accept the robot", "shows a solid green charging light",
                   "has a pin that needs a quick wipe", "is waiting for the robot to reverse into place",
                   "is locked and drawing the expected current", "needs the cable checked before the next session"],
        "actions": ["I will reverse onto the dock and confirm the latch engages",
                    "I will wipe the contacts and retry the connection",
                    "I will leave the robot charging until the scheduled departure",
                    "I will check the cable and report any loose connector",
                    "I will record the charge start time in the session log"],
        "notes": ["The floor markings around the dock are unobstructed.",
                  "The dock is inside the restricted charging zone.",
                  "The cable strain relief looks intact.",
                  "The schedule has a gap before the next task.",
                  "No warning light is visible on the power supply."],
        "user_short": ["Check {thing}.", "Dock status?", "Inspect {thing}."],
        "user_long": ["Please check {thing} and tell me whether the robot can dock safely.",
                      "Before charging, review {thing} and report any alignment problem.",
                      "Inspect {thing} and explain what you will do if the light stays red.",
                      "Give me an update on {thing} and say whether the robot is drawing power."],
    },
    "fleet coordination": {
        "things": ["the fleet schedule", "the shared aisle", "the robot queue", "the zone reservation",
                   "the dispatch board", "the corridor priority", "the lift call", "the task allocation",
                   "the nearby robot", "the traffic rule"],
        "states": ["has two robots waiting near the same junction", "shows an open zone on the east side",
                   "gives the urgent delivery first use of the lift", "needs one task reassigned to avoid a conflict",
                   "is clear for the current robot to proceed", "has a reservation that expires in two minutes"],
        "actions": ["I will hold at the junction until the other robot passes",
                    "I will request the open zone and continue with my task",
                    "I will wait for the dispatch board to update before moving",
                    "I will yield the lift and take the longer route",
                    "I will report my position to the fleet coordinator"],
        "notes": ["The corridor is wide enough for one robot at a time.",
                  "The other robot's indicator shows it is moving.",
                  "The dispatch board updates every few seconds.",
                  "No person is in the shared aisle.",
                  "The urgent delivery is still inside its time window."],
        "user_short": ["Check {thing}.", "Fleet status?", "Review {thing}."],
        "user_long": ["Please check {thing} and tell me whether it is safe to move now.",
                      "We are close to another robot, so review {thing} and explain the priority.",
                      "Before entering the junction, check {thing} and say who should go first.",
                      "Give me an update on {thing} and report any schedule conflict."],
    },
    "safety compliance": {
        "things": ["the safety checklist", "the emergency stop", "the speed limit", "the guarded zone",
                   "the operator badge", "the warning beacon", "the protective bumper", "the risk assessment",
                   "the lockout tag", "the incident log"],
        "states": ["passes the pre-shift safety check", "is in place and tested", "shows the zone is clear of people",
                   "limits motion to the reduced speed setting", "needs a supervisor signature before use",
                   "has one item that was not signed off yesterday"],
        "actions": ["I will complete the remaining checklist item before starting",
                    "I will test the emergency stop and continue if it responds",
                    "I will keep the robot out of the guarded zone until it is clear",
                    "I will log the finding and request supervisor review",
                    "I will reduce speed while the beacon is active"],
        "notes": ["The pre-shift briefing has already taken place.",
                  "The guarded zone is marked on the floor.",
                  "The supervisor is on site for the next hour.",
                  "The emergency stop was tested at the start of the shift.",
                  "No incident was reported during the previous shift."],
        "user_short": ["Check {thing}.", "Safety status?", "Verify {thing}."],
        "user_long": ["Please check {thing} and tell me whether it is safe to begin work.",
                      "Before starting the shift, review {thing} and report any missing sign-off.",
                      "Verify {thing} and explain what you will do if it fails the check.",
                      "Give me an update on {thing} and say whether the zone is clear."],
    },
    "maintenance log": {
        "things": ["the maintenance ticket", "the service interval", "the lubrication record",
                   "the wheel wear reading", "the belt tension", "the last repair note",
                   "the spare parts list", "the technician schedule", "the fault history",
                   "the replacement filter"],
        "states": ["is due in about twenty operating hours", "was completed during the last service",
                   "shows the front wheel is close to the wear limit", "needs a replacement part from the cabinet",
                   "is waiting for a technician to confirm the repair", "has no open faults since the last inspection"],
        "actions": ["I will open a maintenance ticket and pause heavy tasks",
                    "I will note the wear reading and order the spare part",
                    "I will continue the shift but keep the speed reduced",
                    "I will ask the technician to inspect it before the next run",
                    "I will update the service record once the work is done"],
        "notes": ["The spare parts cabinet is accessible during this shift.",
                  "The technician is scheduled to visit later today.",
                  "The robot has completed the expected number of cycles.",
                  "No warning light is active on the drive unit.",
                  "The last service note was signed and filed."],
        "user_short": ["Check {thing}.", "Maintenance status?", "Review {thing}."],
        "user_long": ["Please review {thing} and tell me whether the robot needs service now.",
                      "Before the next shift, check {thing} and report any worn part.",
                      "Inspect {thing} and explain what maintenance action you recommend.",
                      "Give me an update on {thing} and say whether the part should be replaced."],
    },
    "localization": {
        "things": ["the current pose estimate", "the localization map", "the fiducial marker",
                   "the odometry drift", "the scan matching result", "the charging dock pose",
                   "the saved waypoint", "the reference beacon", "the map origin", "the heading estimate"],
        "states": ["matches the saved map within a few centimetres", "shows the robot is near the corridor marker",
                   "has drifted slightly since the last turn", "is still waiting for the map to update",
                   "places the robot at the expected doorway", "needs one more scan to resolve the heading"],
        "actions": ["I will re-localize using the nearest fiducial marker",
                    "I will compare the scan with the saved map and correct the pose",
                    "I will slow down until the pose estimate settles",
                    "I will reset the local map origin and retry the match",
                    "I will save the corrected waypoint in the session log"],
        "notes": ["The marker is visible from the current position.",
                  "The map matches the corridor layout after the recent update.",
                  "The lidar scan is stable and not noisy.",
                  "The robot is stationary while the estimate is checked.",
                  "The saved waypoint is close to the charging dock."],
        "user_short": ["Check {thing}.", "Localization status?", "Verify {thing}."],
        "user_long": ["Please check {thing} and tell me whether the robot knows where it is.",
                      "Before turning, review {thing} and report any drift.",
                      "Inspect {thing} and explain how you would correct the pose.",
                      "Give me an update on {thing} and say whether the marker is visible."],
    },
    "speech interface": {
        "things": ["the voice command", "the speech transcript", "the wake word", "the microphone level",
                   "the language setting", "the confirmation prompt", "the noise profile", "the speaker volume",
                   "the phonetic match", "the last clarification"],
        "states": ["was transcribed correctly with high confidence", "picked up background noise from the fan",
                   "needs confirmation before the robot acts", "matches the expected command phrase",
                   "sounds quieter than the usual speaking level", "contains a word the recognizer is unsure about"],
        "actions": ["I will read the transcript back and ask you to confirm",
                    "I will lower the threshold and listen once more",
                    "I will ignore the noisy fragment and wait for a clear command",
                    "I will increase the microphone gain slightly and retry",
                    "I will log the final recognised command in the session record"],
        "notes": ["The room is quieter than during the previous shift.",
                  "The microphone array is pointed toward the operator.",
                  "The last response was spoken at a normal volume.",
                  "The wake word was detected on the first attempt.",
                  "The interface language is set to English."],
        "user_short": ["Check {thing}.", "Voice status?", "Verify {thing}."],
        "user_long": ["Please check {thing} and tell me whether the command was understood.",
                      "I just spoke to the robot, so review {thing} and report any mismatch.",
                      "Inspect {thing} and explain what you will ask me to confirm.",
                      "Give me an update on {thing} and say whether the background noise caused a problem."],
    },
}

FILLER_CONNECTORS = ["Please also note that", "For context,", "As a reminder,", "After that,",
                     "Before continuing,", "One more detail:"]
LENGTHS = [5, 10, 20, 40, 80]
LEGACY_TOPIC_COUNT = 10
LEGACY_PER_LENGTH = 30
DEFAULT_PER_LENGTH = 120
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


def _make_conversation(cid: int, topic: str, n_turns: int,
                       rng: random.Random, nrng: np.random.Generator) -> dict:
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
    return {"conversation_id": cid, "topic": topic, "target_length": n_turns, "turns": turns}


def _generate_simple(lengths: list[int], per_length: int, seed: int) -> list[dict]:
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    convos, cid = [], 0
    topic_names = list(TOPICS)
    for n_turns in lengths:
        for _ in range(per_length):
            cid += 1
            topic = topic_names[(cid - 1) % len(topic_names)] if seed == 42 else rng.choice(topic_names)
            convos.append(_make_conversation(cid, topic, n_turns, rng, nrng))
    return convos


def _generate_expanded(per_length: int, seed: int) -> list[dict]:
    if per_length < LEGACY_PER_LENGTH:
        raise ValueError(f"per_length must be >= {LEGACY_PER_LENGTH}")
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    legacy_topics = list(TOPICS)[:LEGACY_TOPIC_COUNT]
    all_topics = list(TOPICS)
    convos, cid = [], 0
    for n_turns in LENGTHS:
        for _ in range(LEGACY_PER_LENGTH):
            cid += 1
            topic = (legacy_topics[(cid - 1) % len(legacy_topics)]
                     if seed == 42 else rng.choice(legacy_topics))
            convos.append(_make_conversation(cid, topic, n_turns, rng, nrng))
    extra = per_length - LEGACY_PER_LENGTH
    if extra <= 0:
        return convos
    if extra >= 50 and (extra - 30) % 20 == 0:
        x = (extra - 30) // 20
        new_topics = all_topics[LEGACY_TOPIC_COUNT:]
        cycle = legacy_topics * x + [t for t in new_topics for _ in range(x + 3)]
    else:
        cycle = legacy_topics + all_topics[LEGACY_TOPIC_COUNT:]
    for n_turns in LENGTHS:
        for j in range(extra):
            cid += 1
            topic = cycle[j % len(cycle)]
            convos.append(_make_conversation(cid, topic, n_turns, rng, nrng))
    return convos


def generate(lengths: list[int] | None = None, per_length: int | None = None,
             seed: int = 42) -> list[dict]:
    """Generate the expanded default corpus, or a simple subset when lengths is given.

    The default dataset keeps conversation IDs 1-150 byte-identical to the original seed-42
    corpus so the recorded benchmark run still aligns with those IDs; new conversations start
    at ID 151. With per_length=120 the corpus has 600 conversations / 18,600 turns across 20
    balanced topics and five lengths.
    """
    if lengths is not None:
        return _generate_simple(list(lengths), per_length if per_length is not None else LEGACY_PER_LENGTH, seed)
    per = DEFAULT_PER_LENGTH if per_length is None else per_length
    if per < LEGACY_PER_LENGTH:
        return _generate_simple(list(LENGTHS), per, seed)
    return _generate_expanded(per, seed)

def save(convos: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for c in convos:
            f.write(json.dumps(c) + "\n")


def load(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f]
