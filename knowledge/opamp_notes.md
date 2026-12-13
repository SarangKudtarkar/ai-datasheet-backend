# Two-stage op-amp notes
<!-- Edit freely. Each "## " section is one searchable chunk. -->

## Inputs and trained ranges
Vdd 1.62 to 1.98 V. Temperature -40 to 125 C. wd 2 to 14.
Process corners: tt, ss, ff, sf, fs. Predictions outside these ranges are extrapolation.

## What is wd
wd is a design variable of the two-stage op-amp. Its exact definition and unit have not been documented yet.

## DC gain and UGB
DC gain is the low-frequency open-loop gain in dB. UGB (unity gain bandwidth) is the
frequency where the open-loop gain falls to 1 (0 dB).

## Phase margin and gain margin
Phase margin is 180 degrees plus the loop phase at the unity-gain frequency; 45 to 60 degrees or more
is a common stability target. The sign convention of the predicted Gain_Margin is not yet confirmed,
so do not judge stability from its sign.

## CMRR, PSRR and noise
CMRR is rejection of common-mode signals. PSRR is rejection of supply variation.
Input and output referred noise are reported in V2/Hz. NF is noise figure in dB.

## Accuracy and use
CatBoost models replace simulation for fast design exploration. Accuracy against HSPICE is not
documented here. Confirm a chosen design point in HSPICE before relying on it.
