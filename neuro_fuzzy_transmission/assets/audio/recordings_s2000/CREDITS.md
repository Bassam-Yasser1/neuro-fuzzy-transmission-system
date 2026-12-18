# Engine sound credits

The engine loops in this folder (`on_<rpm>.wav`, `off_<rpm>.wav`) are excerpts derived from:

**"2002-Honda-F20C.ogg"** by **Tyler Riddle** (Wikimedia Commons user Triddle), recorded 2011-09-22
with a microphone in the engine bay of a Honda S2000 (F20C engine).
Source: https://commons.wikimedia.org/wiki/File:2002-Honda-F20C.ogg
License: Creative Commons Attribution 3.0 Unported (CC BY 3.0) - https://creativecommons.org/licenses/by/3.0/

## Changes made

* Short sections were cut from on-throttle pulls (`on_`) and closed-throttle decelerations (`off_`).
* Each excerpt was pitch-flattened to a constant engine speed using the engine's tracked firing
  frequency, cut to a whole number of engine cycles, peak-normalised, and a constant 300 Hz whine and
  sub-25 Hz rumble were filtered out.
* RPM mapping: the number in each file name is the **simulator** RPM the loop is played at. The
  recording's engine speed is 1.5 x that value (the F20C revs to ~9,000 RPM; the simulated engine's
  limit is 6,000 RPM), so e.g. `on_6000.wav` was recorded at ~9,000 RPM.
