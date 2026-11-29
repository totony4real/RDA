# Attribution and licensing status

This is a private release candidate pending author approval of licensing.
Original RDA contributions are not assigned an open-source license by this draft.

VP coefficient conventions and supporting neural-network/data components derive
from the SDA implementation by Francois Rozet. Its original MIT license is
retained in `SDA-LICENSE.txt` where applicable.

The GMRES routine follows the SQG research implementation, which attributes its
origin to the FlowDAS SQG utilities. Its exact upstream attribution and license
must be cleared before publication. The SQG branch additionally retains the
U-Net source attribution to lucidrains/denoising-diffusion-pytorch and its
original MIT notice (https://github.com/lucidrains/denoising-diffusion-pytorch/blob/main/LICENSE).
The intermediary FlowDAS repository (https://github.com/umjiayx/FlowDAS) has no
top-level license in the inspected tree; permission for intermediary changes
must not be assumed from the upstream U-Net license. No baseline
filter implementation is included.
