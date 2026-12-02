"""Extensions of ARTIST used by the calibration pipeline.

ARTIST itself is never modified. This package holds the losses and the per-photo sun
that the pipeline adds on top of it:

contour_loss
    Upper-contour loss.
projection_loss
    Multi-scale projection loss.
loss_functions_ext
    Forward-aim loss (Stage 1) and the robust reductions.
per_sample_sun
    A sun whose width is set per photo.
"""
