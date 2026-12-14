# General two-stage op-amp theory
<!-- Textbook background, not measurements of this design. Please review. -->

## Two-stage topology
A common two-stage op-amp uses a differential input pair with a current-mirror load, followed by a
common-source gain stage. The first stage sets input behaviour and the second adds gain and output swing.

## Miller compensation
A capacitor across the second stage splits the two main poles. The dominant pole moves lower and the
second pole moves higher, which improves stability at the cost of bandwidth.

## Nulling resistor
Feedforward through the compensation capacitor creates a right-half-plane zero that reduces phase.
A series resistor can move this zero to very high frequency or into the left half plane.

## Open-loop gain
Total low-frequency gain is the product of the two stage gains, each about transconductance times
output resistance. Longer channel length raises output resistance and so raises gain.

## Gain-bandwidth trade-off
For a Miller-compensated design, unity gain bandwidth is about input-pair transconductance divided by
the compensation capacitance. A larger capacitor makes the amplifier slower but usually more stable.

## Phase margin
Phase margin is how far the loop phase is from -180 degrees at the unity-gain frequency. Low values
cause overshoot and ringing in the step response.

## Gain margin
Gain margin is how far the loop gain is below 0 dB at the frequency where phase reaches -180 degrees.

## Slew rate
Slew rate is the fastest rate of output voltage change for a large input step. It is limited by the
current available to charge the compensation and load capacitors.

## Settling time
Settling time is how long the output takes after a step to stay within a set error band of its final
value. It depends on slew rate, bandwidth and phase margin.

## Rise and fall time
Rise time and fall time measure the output transition, commonly between 10 and 90 percent. They differ
when the circuit can source and sink different currents.

## Power consumption
Static power is supply voltage times total quiescent current. More bias current usually buys bandwidth
and slew rate.

## Output resistance
Output resistance sets how much the gain drops when driving a resistive load. A common-source output
stage has fairly high open-loop output resistance, which feedback reduces.

## Short-circuit current
Short-circuit current is the current the output delivers when tied to a fixed voltage. It indicates
drive strength.

## Common-mode rejection
CMRR is differential gain divided by common-mode gain. It is limited by device mismatch and by the
finite output resistance of the tail current source.

## Power supply rejection
PSRR tells how little ripple on the supply rail reaches the output. It usually worsens at high frequency.

## Thermal and flicker noise
MOSFET noise has a thermal part that is flat with frequency and a flicker (1/f) part that dominates at
low frequency. Larger input devices reduce flicker noise.

## Input-referred noise
Dividing output noise by the gain gives the equivalent noise at the input, which allows fair comparison
between amplifiers. The first stage usually dominates it.

## Noise figure
Noise figure says how much an amplifier degrades signal-to-noise ratio compared with the source alone.

## Temperature effects
Heating lowers carrier mobility, which reduces transconductance at a given bias, and lowers threshold
voltage. The net effect depends on the bias point.

## Process corners
The letters give NMOS then PMOS speed. ss means both slow, ff both fast, tt typical, and sf and fs are
mixed. Corners cover manufacturing variation.

## Supply voltage effects
A lower supply leaves less headroom to keep transistors in saturation and reduces output swing.
