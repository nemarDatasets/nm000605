bad_contacts.mat
Information about electrodes with epileptic spikes.

ENV_duration.mat
Onset and offset of the speech envelope of each trial.

ENV_low_fullwave.mat
Concatenated envelope of 8 trials.

ENV_low_fullwave-trials.mat
Envelope of each individual trial.

H-ec_brain_all.mat
Information about all contacts at the subject level.
the variable "col_name" contains the columns' name of cellarray in variable "head_ec"

H-ec_brain-new.mat
Information about all contacts.
Column 1: Subject ID
Column 2: Electrode ID
Column 3: Hemisphere
Column 4: Cortex region
Column 5: sub-region
Column 6-8: Coordinate (X,Y,Z)
Column 9: Whether with epileptic spikes excluded (CUT: with)

TMP-subj[i]_pre.mat
SEEG signal of contacts without epileptic spikes for subject i.

TMP-subj[i]_pre_cut.mat
SEEG signal of contacts with epileptic spikes for subject i. 
Note: Not all subjects have epileptic spikes.