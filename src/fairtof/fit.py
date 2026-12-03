"""Multi-peak fit against a peak list (planned).

Input: calibrated, baseline-corrected spectra, the peak shape, the resolution function
and the m/z values of a peak list.
Output: counts per second and its uncertainty for every peak and spectrum. With fixed
peak positions the problem is linear and is solved for all spectra of a file at once.
"""
