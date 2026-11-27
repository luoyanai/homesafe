# Third-party assets and redistribution

This public repository is a source-only release. No blanket license is applied to third-party assets or to the author's research code. The original private-data audit is retained for provenance; the separate data bundle is not part of this public release.

- WBC-AGILE: pinned upstream source, Apache-2.0; embedded RSL-RL has its own BSD-3-Clause notices. Download at setup; notices remain in the checkout.
- MotionBricks: only pinned Git metadata is fetched for historical checkpoint provenance verification; its motion data and working tree are not used or bundled.
- IsaacLab: pinned upstream source, BSD-3-Clause. Download at setup.
- Isaac Sim, G1 USD, NVIDIA F_Business_02 character and animations, MDL shaders: NVIDIA asset/SDK license terms apply. Download public assets from their listed official endpoints; obtain shaders from the licensed SDK installation. Derived character geometry in the local scenes and skin archive retains those terms.
- Poly Haven texture/HDR files: CC0; download at setup. URLs and SHA256 in manifests/downloads.json.
- Roomscan photographs, scene geometry, edited textures and project policy checkpoints: project data, not available at a public URL or included in this repository. A separately provided local data archive is intended for authorized collaboration; no additional public redistribution license is asserted here.
- The original table oak/window texture origin is not fully documented. Preserve provenance and resolve ownership before a public asset release; the local package does not relabel these as CC0.

The Git-ready code archive excludes downloaded assets, SDK materials, checkpoints, room imagery and rollout recordings. Both archives exclude all prerecorded videos and final films, the Isaac installation, `.runtime/`, vendor directories, and downloaded caches. Videos are generated on the receiving computer. The separate local-data archive contains required custom checkpoints, static project data and derived scenes; share it separately under applicable terms. See docs/EXTERNAL_ASSETS_AUDIT.json.
